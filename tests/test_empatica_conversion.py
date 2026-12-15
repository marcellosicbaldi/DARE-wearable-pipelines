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

    def test_all_records_sort_by_acquisition_anchor_without_filling_gaps_and_load_downstream(self):
        files = [write_avro(self.root/"a.avro", [record(START_US+60_000_000)]),
                 write_avro(self.root/"z.avro", [record()])]
        output = self.root/"silver/900001/T0/Empatica"
        result = convert_empatica_avro_files(files, output)
        self.assertEqual(result["records_processed"], 2)
        acc = pd.read_parquet(output/"acc.parquet")
        self.assertEqual(len(acc), 640)
        self.assertEqual(acc.index[0], pd.Timestamp("2024-01-01T00:00Z"))
        self.assertEqual(acc.index[320], pd.Timestamp("2024-01-01T00:01Z"))
        np.testing.assert_array_equal(acc.to_numpy(), np.tile([0.,-.5,1.], (640,1)))
        from dare_wearables.wrist.circadian.empatica import find_empatica_parquet_files, load_empatica_recording
        paths = find_empatica_parquet_files(self.root/"silver", "900001")
        _, loaded, _, info = load_empatica_recording(**paths)
        pd.testing.assert_frame_equal(loaded, acc)
        self.assertEqual(info["time_policy"], "utc-acquisition-v1")

    def test_legacy_outputs_are_immutable_even_with_overwrite(self):
        source = write_avro(self.root/"input.avro", [record()])
        output = self.root/"out";output.mkdir()
        target = output/"acc.parquet";target.write_bytes(b"legacy")
        with self.assertRaisesRegex(FileExistsError, "Legacy outputs"):
            convert_empatica_avro_files([source], output, overwrite=True)
        self.assertEqual(target.read_bytes(), b"legacy")

    def test_staging_failure_preserves_existing_utc_tables(self):
        source = write_avro(self.root/"input.avro", [record()])
        output = self.root/"out"
        convert_empatica_avro_files([source], output)
        before = {p.name:p.read_bytes() for p in output.iterdir()}
        original = pd.DataFrame.to_parquet
        def fail_second(frame, path, **kwargs):
            if Path(path).name == "ppg.parquet": raise OSError("synthetic disk failure")
            return original(frame,path,**kwargs)
        with patch.object(pd.DataFrame,"to_parquet",fail_second), self.assertRaises(OSError):
            convert_empatica_avro_files([source],output,overwrite=True)
        self.assertEqual({p.name:p.read_bytes() for p in output.iterdir()},before)

    def test_batch_verifies_policy_and_input_identity_before_skipping(self):
        bronze,silver=self.root/"bronze",self.root/"silver"
        source=write_avro(bronze/"900001/T0/Empatica/raw_data/v6/input.avro",[record()])
        self.assertEqual(convert_empatica_dataset(bronze,silver)[0]["status"],"completed")
        self.assertEqual(convert_empatica_dataset(bronze,silver)[0]["status"],"skipped")
        write_avro(source,[record(START_US+10_000_000)])
        self.assertEqual(convert_empatica_dataset(bronze,silver)[0]["status"],"failed")
        self.assertEqual(convert_empatica_recording(bronze,silver,participant="900002")["reason"],"No AVRO files")

    def test_gp_imports_and_historical_resampling_paths_share_the_implementation(self):
        for name in ("empatica","read_avro_mod"):
            self.assertIs(importlib.import_module("fallspredict_gp_pipeline.wrist.data_io."+name),
                          importlib.import_module("dare_wearables.wrist.data_io."+name))
        shared=importlib.import_module("dare_wearables.common.resample_signal")
        for package in ("dare_wearables","fallspredict_gp_pipeline","fallspredict_pipeline"):
            self.assertIs(importlib.import_module(package+".lower_back.utils.resample_signal"),shared)

    def test_single_record_reader_never_silently_truncates_multi_record_files(self):
        source=write_avro(self.root/"input.avro",[record(),record(START_US+60_000_000)])
        self.assertEqual(len(list(ReadEmpaticaAvro().iter_read(file=source))),2)
        with self.assertRaisesRegex(ValueError,"Multiple AVRO records"):
            ReadEmpaticaAvro().read(file=source)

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



if __name__ == "__main__":
    unittest.main()
