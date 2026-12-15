import struct

import numpy as np
import pandas as pd
from .timestamp_quality import TimestampOptions, quarantine_plan
from .clock import resolve_recording_clock, clock_configuration
from dare_wearables.common.output_state import signature
from dare_wearables.common.time import TIME_POLICY, device_clock_to_utc, resolve_duplicates


PACKET_SIZE = 512
ACC_SENSITIVITY = {4: 1 / (2 * 4096), 8: 1 / 4096, 16: 2 / 4096, 30: 4 / 4096}
GYRO_SENSITIVITY = {500: 1 / 65.5, 1000: 1 / 32.8, 2000: 1 / 16.4, 4000: 1 / 8.2}


def decode_dp7_timestamp_vector(ts_uint32, frac_uint16):
    year = ((ts_uint32 >> 26) & 0x3F) + 2000
    month = (ts_uint32 >> 22) & 0x0F
    day = (ts_uint32 >> 17) & 0x1F
    hour = (ts_uint32 >> 12) & 0x1F
    minute = (ts_uint32 >> 6) & 0x3F
    second = ts_uint32 & 0x3F
    base_ns = np.datetime64(
        f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{second:02d}"
    )
    return base_ns + np.timedelta64(int(frac_uint16 * 1e9 / 65536), "ns")


def effective_sample_rate(sample_rate, modifier):
    if modifier == 1:
        return sample_rate
    if modifier > 1:
        return sample_rate / modifier
    if modifier < -1:
        return sample_rate * (-modifier)
    if modifier == 0:
        return 1 / sample_rate
    if modifier == -1:
        return 1 / (sample_rate * 60)
    return sample_rate


def packet_sample_times_vector(ts, frac, ts_offset, sample_rate, modifier, sample_count):
    fs = effective_sample_rate(sample_rate, modifier)
    base_time = decode_dp7_timestamp_vector(ts, frac)
    start_time = base_time - np.timedelta64(int(ts_offset * 1e9 / fs), "ns")
    offsets = np.arange(sample_count) * (1e9 / fs)
    return start_time + offsets.astype("timedelta64[ns]")


def read_dp7_as_dataframe_fast(filename, acc_sens=8, gyro_sens=500, verbose=1, *, timestamps=None,
                              packet_start=0, packet_limit=None):
    timestamps = timestamps or TimestampOptions()
    timestamps.validate()
    requested_timestamps = timestamps
    timestamps, clock_resolution = resolve_recording_clock(filename, timestamps)
    if packet_start < 0 or (packet_limit is not None and packet_limit <= 0):
        raise ValueError("Packet start must be nonnegative and limit must be positive.")
    drop_packets, quality = (quarantine_plan(filename) if timestamps.policy != "strict" else
                             (set(), {"policy": "strict", "revision": 1, "input_identity": signature({}, [filename]), "events": [],
                                      "recording_discontinuities": [], "streams": []}))
    acc_factor = ACC_SENSITIVITY[acc_sens]
    gyr_factor = GYRO_SENSITIVITY[gyro_sens]

    acc_list, gyr_list = [], []
    acc_times, gyr_times = [], []
    rates = set()
    previous_packets = {}

    with open(filename, "rb") as f:
        f.seek(0, 2)
        filesize = f.tell()
        num_packets = filesize // PACKET_SIZE
        if filesize % PACKET_SIZE:
            raise ValueError("Incomplete OMX sector.")
        f.seek(packet_start * PACKET_SIZE)
        if verbose:
            print(f"Packets: {num_packets}")

        stop = num_packets if packet_limit is None else min(num_packets, packet_start + packet_limit)
        for packet_index in range(packet_start, stop):
            packet = f.read(PACKET_SIZE)
            if not packet:
                break
            if packet_index in drop_packets:
                continue

            sid = packet[1:2]
            if sid not in (b"a", b"g"):
                continue
            sample_count = struct.unpack_from("<H", packet, 22)[0]
            if sample_count == 0 or sample_count > 80:
                continue

            ts_uint = struct.unpack_from("<I", packet, 8)[0]
            frac = struct.unpack_from("<H", packet, 12)[0]
            ts_offset = struct.unpack_from("<h", packet, 14)[0]
            sample_rate = struct.unpack_from("<H", packet, 16)[0]
            modifier = struct.unpack_from("<b", packet, 18)[0]
            if sample_rate == 0:
                raise ValueError("Invalid zero sample rate in sensor packet")

            rates.add(effective_sample_rate(sample_rate, modifier))
            raw = np.frombuffer(packet[24 : 24 + sample_count * 6], dtype="<i2").reshape(-1, 3)
            times = packet_sample_times_vector(
                ts_uint, frac, ts_offset, sample_rate, modifier, sample_count
            )
            sequence = struct.unpack_from("<I", packet, 4)[0]
            previous = previous_packets.get(sid)
            if timestamps.policy == "strict" and previous and sequence != previous["sequence"] + 1:
                # Preserve counter discontinuities even when the clock remains
                # contiguous. They define analysis boundaries, not DST repairs.
                expected = previous["last"] + np.timedelta64(int(1e9/effective_sample_rate(sample_rate, modifier)), "ns")
                quality["recording_discontinuities"].append({
                    "stream": sid.decode(), "file_packet": packet_index,
                    "previous_sequence": previous["sequence"], "sequence": sequence,
                    "sequence_delta": sequence-previous["sequence"],
                    "start": str(expected), "end": str(times[0]),
                    "gap_seconds": float((times[0]-expected)/np.timedelta64(1,"s"))})
            previous_packets[sid] = {"sequence": sequence, "last": times[-1]}

            if sid == b"a":
                acc_list.append(raw * acc_factor)
                acc_times.append(times)
            elif sid == b"g":
                gyr_list.append(raw * gyr_factor)
                gyr_times.append(times)

    if not acc_list or not gyr_list:
        raise ValueError("Both accelerometer and gyroscope streams are required.")
    if len(rates) != 1:
        raise ValueError("Sensor streams have inconsistent sampling rates.")
    rate = rates.pop()
    acc = pd.DataFrame(np.vstack(acc_list), columns=["ax", "ay", "az"])
    gyr = pd.DataFrame(np.vstack(gyr_list), columns=["gx", "gy", "gz"])
    acc["datetime"] = pd.to_datetime(np.concatenate(acc_times))
    gyr["gyro_datetime"] = pd.to_datetime(np.concatenate(gyr_times))
    for stream, time_col in ((acc, "datetime"), (gyr, "gyro_datetime")):
        if not stream[time_col].is_monotonic_increasing or (
                timestamps.duplicate_policy == "reject" and stream[time_col].duplicated().any()):
            raise ValueError("Sensor stream timestamps must be strictly increasing.")
        stream[time_col] = device_clock_to_utc(
            stream[time_col], basis=timestamps.clock_basis,
            offset_minutes=timestamps.utc_offset_minutes, evidence=timestamps.clock_evidence)
    if timestamps.duplicate_policy == "exclude_conflicts":
        quality["duplicate_audit"] = {}
        normalized = []
        for label, stream, column in (("acc", acc, "datetime"), ("gyro", gyr, "gyro_datetime")):
            retained, audit = resolve_duplicates(stream.set_index(column), frequency=rate)
            normalized.append(retained.reset_index())
            quality["duplicate_audit"][label] = audit
        acc, gyr = normalized
    # Quarantine decisions remain based on raw packet clocks. Normalize event
    # intervals only after the existing pattern/checksum/counter validation.
    for event in [*quality.get("events", []), *quality.get("recording_discontinuities", [])]:
        for key in ("start", "end", "anchor_time"):
            if key in event:
                event["raw_" + key] = event[key]
                event[key] = device_clock_to_utc(
                    [event[key]], basis=timestamps.clock_basis,
                    offset_minutes=timestamps.utc_offset_minutes,
                    evidence=timestamps.clock_evidence)[0].isoformat()
    quality["time_policy"] = TIME_POLICY
    quality["clock_basis"] = timestamps.clock_basis
    quality["utc_offset_minutes"] = timestamps.utc_offset_minutes
    quality["clock_evidence"] = timestamps.clock_evidence
    quality["clock_resolution"] = clock_resolution
    if clock_configuration(requested_timestamps) != clock_resolution["configuration"]:
        raise ValueError("Clock configuration changed during reading.")
    quality["bounded_packet_read"] = {"start": packet_start, "stop": stop}
    # Quarter-period tolerance accommodates timestamp quantization, without
    # attaching a sample from an adjacent sample interval or a missing packet.
    df = pd.merge_asof(acc, gyr, left_on="datetime", right_on="gyro_datetime",
                       direction="nearest", tolerance=pd.Timedelta(seconds=0.25 / rate))
    df = df.dropna(subset=["gyro_datetime"]).copy()
    if df.empty:
        raise ValueError("Sensor streams have no aligned samples.")
    if df.gyro_datetime.duplicated().any():
        raise ValueError("Sensor alignment would reuse a gyroscope sample.")
    max_alignment_error_ns = int((df.datetime-df.gyro_datetime).abs().max().value)
    df = df.drop(columns="gyro_datetime").reset_index(drop=True)
    df.attrs["sample_rate_hz"] = rate
    df.attrs["unmatched_acc_samples"] = len(acc) - len(df)
    df.attrs["unmatched_gyr_samples"] = len(gyr) - len(df)

    df_rotated = df.copy()
    df_rotated["ay"] = df["ax"]
    df_rotated["ax"] = -df["ay"]
    df_rotated["gy"] = df["gx"]
    df_rotated["gx"] = -df["gy"]

    quality["alignment"] = {"aligned_samples": len(df),
        "unmatched_acc_samples": len(acc)-len(df), "unmatched_gyr_samples": len(gyr)-len(df),
        "tolerance_seconds": .25/rate, "max_alignment_error_ns": max_alignment_error_ns,
        "gyro_sample_reuse": False}
    if quality.get("input_identity") is not None and quality["input_identity"] != signature({}, [filename]):
        raise ValueError("OMX source changed during reading.")
    df_rotated.attrs["timestamp_quality"] = quality

    return df_rotated
