"""EmbracePlus AVRO decoding adapted from the supplied LG-SYNC reader.

The default preserves the historical silver convention: acceleration in g,
aligned to BVP/PPG, and epoch seconds shifted by each record's timezone offset
for conversion to naive local datetimes. Temperature keeps its native cadence.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
from avro.datafile import DataFileReader
from avro.io import DatumReader

from dare_wearables.common.resample_signal import apply_resample_empatica


class ReadEmpaticaAvro:
    """Read EmbracePlus streams, optionally aligning acceleration to BVP.

    With resampling enabled, return top-level `time`, `fs`, `bvp`, `acc`,
    `time_temp`, `fs_temp`, `temp`, `time_eda`, `fs_eda`, `eda` and
    `tags`. Empty optional streams return empty arrays. Steps and systolic
    peaks remain dictionaries. Without resampling, BVP remains at the top
    level and the other streams remain dictionaries at their native cadence.

    Passing `tz_name` to a read method retains UTC epoch seconds, as in the
    original reader; timezone conversion is then the caller's responsibility.
    """

    def __init__(self, trim_keys=None, resample_to_bvp: bool = True):
        if trim_keys is not None:
            raise NotImplementedError("AVRO trimming is not supported.")
        self.resample_to_bvp = resample_to_bvp

    @staticmethod
    def _sampled_stream(raw: dict, *, axes: bool = False) -> dict:
        if axes:
            values = np.column_stack([raw.get(axis, []) for axis in ("x", "y", "z")])
        else:
            values = np.asarray(raw.get("values", []))
        fs = float(raw.get("samplingFrequency", 0))
        if len(values) == 0:
            return {"time": np.empty(0), "fs": fs, "values": values}
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("A nonempty AVRO stream needs a positive samplingFrequency.")
        if axes:
            params = raw["imuParams"]
            digital_range = params["digitalMax"] - params["digitalMin"]
            if digital_range <= 0:
                raise ValueError("Invalid accelerometer digital range.")
            values = ((values - params["digitalMin"]) / digital_range
                      * (params["physicalMax"] - params["physicalMin"])
                      + params["physicalMin"])
        else:
            # Preserve the supplied reader's frequency rounding for scalar streams.
            fs = float(np.round(fs, decimals=3))
            if fs <= 0:
                raise ValueError("samplingFrequency rounds to zero.")
        start = raw["timestampStart"] / 1e6
        time = start + np.arange(len(values), dtype=np.float64) / fs
        return {"time": time, "fs": fs, "values": np.ascontiguousarray(values)}

    def get_datastreams(self, raw_record: dict) -> dict:
        """Decode one rawData dictionary without applying its timezone offset."""
        acc = self._sampled_stream(raw_record.get("accelerometer", {}), axes=True)
        bvp = self._sampled_stream(raw_record.get("bvp", {}))
        temperature = self._sampled_stream(raw_record.get("temperature", {}))
        eda = self._sampled_stream(raw_record.get("eda", {}))
        steps = self._sampled_stream(raw_record.get("steps", {}))
        tags = np.asarray(raw_record.get("tags", {}).get("tagsTimeMicros", []),
                          dtype=np.float64) / 1e6
        peaks = np.asarray(raw_record.get("systolicPeaks", {}).get("peaksTimeNanos", []),
                           dtype=np.float64) / 1e9
        streams = {
            "time": bvp["time"], "fs": bvp["fs"], "bvp": bvp["values"],
            "systolic_peaks": {"values": peaks}, "steps": steps,
        }
        if not self.resample_to_bvp:
            streams.update({
                "acc": acc,
                "temperature": {"time_temp": temperature["time"],
                                "fs_temp": temperature["fs"], "temp": temperature["values"]},
                "eda": {"time_eda": eda["time"], "fs_eda": eda["fs"], "eda": eda["values"]},
                "tags": {"tags": tags},
            })
            return streams

        if not len(acc["time"]) or not len(bvp["time"]):
            raise ValueError("Acceleration and BVP must both contain samples to resample.")
        if np.isclose(acc["fs"], bvp["fs"], atol=1e-3):
            # Historical equal-frequency alignment: nearest BVP sample, with
            # endpoint padding when the accelerometer starts/ends slightly apart.
            offset = int(np.argmin(np.abs(bvp["time"] - acc["time"][0])))
            aligned = np.empty((len(bvp["time"]), 3), dtype=np.float64)
            aligned[:offset] = acc["values"][0]
            count = min(len(acc["values"]), len(aligned) - offset)
            aligned[offset:offset + count] = acc["values"][:count]
            aligned[offset + count:] = acc["values"][-1]
        else:
            time, (aligned,) = apply_resample_empatica(
                time=acc["time"], time_rs=bvp["time"], data=(acc["values"],),
                aa_filter=True, fs=acc["fs"],
            )
            if len(time) != len(aligned):
                raise ValueError("Resampled acceleration does not match the BVP time grid.")
            # The shared helper clips target timestamps beyond the source end.
            streams["time"] = time
            streams["bvp"] = bvp["values"][:len(time)]
        streams.update({
            "acc": aligned,
            "time_temp": temperature["time"], "fs_temp": temperature["fs"],
            "temp": temperature["values"],
            "time_eda": eda["time"], "fs_eda": eda["fs"], "eda": eda["values"],
            "tags": tags,
        })
        return streams

    def read_record(self, record: dict, *, tz_name: str | None = None) -> dict:
        """Decode a record already read by an AVRO DataFileReader."""
        result = self.get_datastreams(record["rawData"])
        offset = record["timezone"] if tz_name is None else 0

        def shift(stream: dict) -> None:
            for key, value in stream.items():
                if key in {"time", "time_temp", "time_eda", "tags"} and isinstance(value, np.ndarray):
                    stream[key] = value + offset
                elif isinstance(value, dict):
                    shift(value)

        shift(result)
        result["systolic_peaks"]["values"] += offset
        return result

    def iter_read(self, *, file: str | Path, tz_name: str | None = None) -> Iterator[dict]:
        """Yield every record in a file, closing the file when iteration ends."""
        with Path(file).open("rb") as source, DataFileReader(source, DatumReader()) as reader:
            for record in reader:
                yield self.read_record(record, tz_name=tz_name)

    def read(self, *, file: str | Path, tz_name: str | None = None) -> dict:
        """Read a single-record file; use iter_read for multi-record containers."""
        records = self.iter_read(file=file, tz_name=tz_name)
        try:
            first = next(records)
            if next(records, None) is not None:
                raise ValueError("Multiple AVRO records; use iter_read to retain every record.")
            return first
        except StopIteration:
            raise ValueError(f"No records in AVRO file: {file}") from None
        finally:
            records.close()
