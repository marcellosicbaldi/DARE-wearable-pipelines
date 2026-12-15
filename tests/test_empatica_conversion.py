"""Synthetic AVRO containers verify the bronze-to-silver signal contract."""
from contextlib import chdir
import importlib
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from avro.datafile import DataFileWriter
from avro.io import DatumWriter
from avro.schema import parse

from dare_wearables.wrist.data_io.empatica import (
    convert_empatica_avro_files, convert_empatica_dataset, convert_empatica_recording,
)
from dare_wearables.wrist.data_io.read_avro_mod import ReadEmpaticaAvro


START_US = 1_704_067_200_000_000  # Invented 2024-01-01 UTC fixture.


def _record_type(name, fields):
    return {"type": "record", "name": name,
            "fields": [{"name": key, "type": value} for key, value in fields]}


def _array(kind):
    return {"type": "array", "items": kind}


SCALAR = _record_type("SampledScalar", [
    ("timestampStart", "long"), ("samplingFrequency", "double"), ("values", _array("double")),
])
SCHEMA = parse(json.dumps(_record_type("EmbracePlusFixture", [
    ("timezone", "int"),
    ("rawData", _record_type("RawData", [
        ("accelerometer", _record_type("Accelerometer", [
            ("timestampStart", "long"), ("samplingFrequency", "double"),
            ("imuParams", _record_type("ImuParameters", [
                (key, "double") for key in ("physicalMin", "physicalMax", "digitalMin", "digitalMax")
            ])),
            ("x", _array("int")), ("y", _array("int")), ("z", _array("int")),
        ])),
        ("bvp", SCALAR), ("temperature", "SampledScalar"), ("eda", "SampledScalar"),
        ("steps", "SampledScalar"),
        ("tags", _record_type("Tags", [("tagsTimeMicros", _array("long"))])),
        ("systolicPeaks", _record_type("Peaks", [("peaksTimeNanos", _array("long"))])),
    ])),
])))


def record(start=START_US, *, duration=5, acc_fs=64, ppg_fs=64, offset=3600):
    def scalar(fs, values):
        return {"timestampStart": start, "samplingFrequency": float(fs), "values": values}
    count = int(duration * acc_fs)
    return {
        "timezone": offset,
        "rawData": {
            "accelerometer": {
                "timestampStart": start, "samplingFrequency": float(acc_fs),
                "imuParams": {"physicalMin": -2., "physicalMax": 2.,
                              "digitalMin": -100., "digitalMax": 100.},
                "x": [0] * count, "y": [-25] * count, "z": [50] * count,
            },
            "bvp": scalar(ppg_fs, np.arange(int(duration * ppg_fs), dtype=float).tolist()),
            "temperature": scalar(1, [32.] * int(duration)),
            "eda": scalar(4, []), "steps": scalar(1, []),
            "tags": {"tagsTimeMicros": [start + 1_000_000]},
            "systolicPeaks": {"peaksTimeNanos": [start * 1000 + 1_000_000_000]},
        },
    }


def write_avro(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as target, DataFileWriter(target, DatumWriter(), SCHEMA) as writer:
        for item in records:
            writer.append(item)
    return path


class EmpaticaConversionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_all_records_are_sorted_without_filling_gaps_and_load_in_wrist_pipelines(self):
        later = record(START_US + 60_000_000)
        earlier = record()
        missing_temp = record(START_US + 120_000_000)
        missing_temp["rawData"]["temperature"]["values"] = []
        short = record(START_US + 180_000_000, duration=2)
        files = [
            write_avro(self.root / "a.avro", [later, missing_temp, short]),
            write_avro(self.root / "z.avro", [earlier]),
        ]
        output = self.root / "silver" / "900001" / "T0" / "Empatica"
        result = convert_empatica_avro_files(files, output)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["records_processed"], 3)
        self.assertEqual(result["records_skipped"], 1)
        self.assertIn("shorter than 4", result["skipped_records"][0]["reason"])
        acc = pd.read_parquet(output / "acc.parquet")
        ppg = pd.read_parquet(output / "ppg.parquet")
        temp = pd.read_parquet(output / "temp.parquet")
        self.assertEqual(acc.columns.tolist(), ["x", "y", "z"])
        self.assertEqual(ppg.columns.tolist(), ["ppg"])
        self.assertEqual(temp.columns.tolist(), ["temp"])
        self.assertEqual((len(acc), len(ppg), len(temp)), (960, 960, 10))
        self.assertIsNone(acc.index.tz)
        self.assertEqual(acc.index[0], pd.Timestamp("2024-01-01 01:00:00"))
        self.assertEqual(acc.index[320], pd.Timestamp("2024-01-01 01:01:00"))
        self.assertTrue(acc.index.is_monotonic_increasing)
        pd.testing.assert_index_equal(acc.index, ppg.index)
        np.testing.assert_array_equal(acc.to_numpy(), np.tile([0., -.5, 1.], (960, 1)))
        np.testing.assert_array_equal(ppg["ppg"], np.tile(np.arange(320), 3))
        report = json.loads((output / "empatica_conversion.json").read_text())
        self.assertEqual(report["sample_counts"], {"acc": 960, "ppg": 960, "temp": 10})

        from dare_wearables.wrist.circadian.empatica import (
            find_empatica_parquet_files, load_empatica_recording,
        )
        from dare_wearables.wrist.heart_rate.io import load_ppg
        from dare_wearables.wrist.heart_rate_variability.io import load_acc
        paths = find_empatica_parquet_files(self.root / "silver", "900001")
        _, loaded_acc, loaded_temp, info = load_empatica_recording(**paths)
        pd.testing.assert_frame_equal(loaded_acc, acc)
        pd.testing.assert_frame_equal(loaded_temp, temp)
        pd.testing.assert_frame_equal(load_ppg(output / "ppg.parquet"), ppg)
        pd.testing.assert_frame_equal(load_acc(output / "acc.parquet"), acc)
        self.assertEqual(info["accel_freq_hz"], 64.)

    def test_optional_streams_and_explicit_utc_reader_mode(self):
        item = record()
        local = ReadEmpaticaAvro().read_record(item)
        utc = ReadEmpaticaAvro().read_record(item, tz_name="Europe/Rome")
        for name in ("time", "time_temp", "tags"):
            np.testing.assert_array_equal(local[name] - utc[name], 3600.)
        self.assertEqual(local["systolic_peaks"]["values"][0]
                         - utc["systolic_peaks"]["values"][0], 3600.)
        self.assertEqual(len(local["eda"]), 0)
        for name in ("eda", "tags", "systolicPeaks", "steps"):
            item["rawData"].pop(name)
        decoded = ReadEmpaticaAvro().read_record(item)
        self.assertEqual(len(decoded["acc"]), 320)
        self.assertEqual(len(decoded["tags"]), 0)
        native = ReadEmpaticaAvro(resample_to_bvp=False).read_record(item)
        np.testing.assert_array_equal(native["acc"]["time"], decoded["time"])
        np.testing.assert_array_equal(native["temperature"]["time_temp"], decoded["time_temp"])

    def test_differing_frequencies_use_shared_resampling_and_keep_acc_ppg_aligned(self):
        from dare_wearables.common.resample_signal import apply_resample_empatica
        item = record(acc_fs=32)
        source = write_avro(self.root / "input.avro", [item])
        convert_empatica_avro_files([source], self.root / "out")
        acc = pd.read_parquet(self.root / "out" / "acc.parquet")
        ppg = pd.read_parquet(self.root / "out" / "ppg.parquet")
        time, (expected,) = apply_resample_empatica(
            time=START_US / 1e6 + np.arange(160) / 32,
            time_rs=START_US / 1e6 + np.arange(320) / 64,
            data=(np.tile([0., -.5, 1.], (160, 1)),), fs=32.,
        )
        self.assertEqual(len(acc), len(time))
        self.assertEqual(len(acc), 319)
        pd.testing.assert_index_equal(acc.index, ppg.index)
        np.testing.assert_allclose(acc.to_numpy(), expected)

    def test_duration_filter_uses_recorded_rate_and_handles_empty_zero_frequency_containers(self):
        valid = record(acc_fs=32, ppg_fs=32, duration=4)
        invalid = record()
        invalid["rawData"]["bvp"]["samplingFrequency"] = 0.
        empty = record()
        for axis in ("x", "y", "z"):
            empty["rawData"]["accelerometer"][axis] = []
        source = write_avro(self.root / "input.avro", [valid, invalid, empty])
        empty_file = write_avro(self.root / "empty.avro", [])
        result = convert_empatica_avro_files([source, empty_file], self.root / "out")
        self.assertEqual(result["records_processed"], 1)
        self.assertEqual(result["records_skipped"], 3)
        self.assertEqual(result["sample_counts"]["acc"], 128)
        skipped = convert_empatica_avro_files(
            [write_avro(self.root / "short.avro", [record(duration=2)])],
            self.root / "no_valid",
        )
        self.assertEqual(skipped["status"], "skipped")
        self.assertFalse((self.root / "no_valid").exists())

    def test_overlapping_records_missing_temperature_and_nonfinite_samples_publish_nothing(self):
        no_temperature = record()
        no_temperature["rawData"]["temperature"]["values"] = []
        nonfinite = record()
        nonfinite["rawData"]["bvp"]["values"][20] = float("nan")
        for items, message in (([record(), record()], "duplicate timestamps"),
                               ([no_temperature], "No temperature"),
                               ([nonfinite], "non-finite")):
            with self.subTest(message=message):
                source = write_avro(self.root / "invalid.avro", items)
                with self.assertRaisesRegex(ValueError, message):
                    convert_empatica_avro_files([source], self.root / "invalid_out")
                self.assertFalse((self.root / "invalid_out").exists())
        source = write_avro(self.root / "input.avro", [record()])
        with self.assertRaisesRegex(ValueError, "duplicate paths"):
            convert_empatica_avro_files([source, source], self.root / "invalid_out")

    def test_existing_outputs_require_opt_in_and_staging_failure_preserves_old_tables(self):
        source = write_avro(self.root / "input.avro", [record()])
        output = self.root / "out"
        convert_empatica_avro_files([source], output)
        before = {path.name: path.read_bytes() for path in output.iterdir()}
        with self.assertRaises(FileExistsError):
            convert_empatica_avro_files([source], output)
        original = pd.DataFrame.to_parquet

        def fail_second(frame, path, **kwargs):
            if Path(path).name == "ppg.parquet":
                raise OSError("synthetic disk failure")
            return original(frame, path, **kwargs)

        with patch.object(pd.DataFrame, "to_parquet", fail_second):
            with self.assertRaisesRegex(OSError, "synthetic disk failure"):
                convert_empatica_avro_files([source], output, overwrite=True)
        self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()}, before)
        convert_empatica_avro_files([source], output, overwrite=True, parquet_engine="pyarrow")
        self.assertEqual(len(pd.read_parquet(output / "acc.parquet")), 320)

    def test_batch_discovers_participants_and_reports_missing_partial_and_existing_outputs(self):
        bronze, silver = self.root / "bronze", self.root / "silver"
        write_avro(bronze / "900001/T0/Empatica/raw_data/v6/input.avro", [record()])
        write_avro(bronze / "900002/T0/Empatica/raw_data/v6/input.avro", [record()])
        (bronze / ".hidden").mkdir()
        partial = silver / "900002/T0/Empatica/acc.parquet"
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"existing partial output")
        first = convert_empatica_dataset(bronze, silver, visits=("T0", "T1"))
        self.assertEqual([(r["participant"], r["visit"], r["status"]) for r in first], [
            ("900001", "T0", "completed"), ("900001", "T1", "skipped"),
            ("900002", "T0", "failed"), ("900002", "T1", "skipped"),
        ])
        self.assertEqual(partial.read_bytes(), b"existing partial output")
        second = convert_empatica_dataset(bronze, silver, participant_ids=["900001"])
        self.assertEqual(second[0]["reason"], "Parquet files already exist")
        missing = convert_empatica_recording(bronze, silver, participant="900003")
        self.assertEqual(missing["reason"], "No AVRO files")

    def test_gp_imports_and_all_historical_resampling_paths_share_the_implementation(self):
        for name in ("empatica", "read_avro_mod"):
            self.assertIs(importlib.import_module("fallspredict_gp_pipeline.wrist.data_io." + name),
                          importlib.import_module("dare_wearables.wrist.data_io." + name))
        shared = importlib.import_module("dare_wearables.common.resample_signal")
        for package in ("dare_wearables", "fallspredict_gp_pipeline", "fallspredict_pipeline"):
            self.assertIs(importlib.import_module(package + ".lower_back.utils.resample_signal"), shared)

    def test_notebook_runs_with_private_configuration_from_notebooks_directory(self):
        bronze, silver = self.root / "bronze", self.root / "silver"
        write_avro(bronze / "900001/T0/Empatica/raw_data/v6/input.avro", [record()])
        configuration = self.root / "configs" / "empatica_conversion.local.toml"
        configuration.parent.mkdir()
        configuration.write_text(
            "[empatica_conversion]\n"
            f"bronze_root = {json.dumps(str(bronze))}\n"
            f"silver_root = {json.dumps(str(silver))}\n"
            'participant_ids = ["900001"]\nvisits = ["T0"]\n'
        )
        notebook = json.loads((Path(__file__).resolve().parents[1]
                               / "notebooks/process_empatica.ipynb").read_text())
        notebook_dir = self.root / "notebooks"
        notebook_dir.mkdir()
        namespace = {}
        with chdir(notebook_dir), patch.object(sys, "path", list(sys.path)):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), "process_empatica.ipynb", "exec"), namespace)
        self.assertEqual(namespace["results"][0]["status"], "completed")
        self.assertEqual(len(pd.read_parquet(silver / "900001/T0/Empatica/acc.parquet")), 320)

    def test_single_record_reader_rejects_silent_truncation_of_multi_record_files(self):
        source = write_avro(self.root / "multi.avro", [record(), record(START_US + 60_000_000)])
        self.assertEqual(len(list(ReadEmpaticaAvro().iter_read(file=source))), 2)
        with self.assertRaisesRegex(ValueError, "Multiple AVRO records"):
            ReadEmpaticaAvro().read(file=source)
        empty = write_avro(self.root / "empty.avro", [])
        with self.assertRaisesRegex(ValueError, "No records"):
            ReadEmpaticaAvro().read(file=empty)


if __name__ == "__main__":
    unittest.main()
