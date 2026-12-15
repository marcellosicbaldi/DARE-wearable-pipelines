"""Standalone JSON-lines inference process, run with the wav2sleep interpreter.

Only standard-library modules are imported by the notebook environment.
The pinned upstream package retains its own MIT license; no source is vendored.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import distributions
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

SOURCE_COMMIT = "278e30463c8149c4e6899b8784da492fec695bd9"
MODEL_REVISION = "8b6e46ab3ef6e3945282b81f631933c59db0b205"
SOURCE_HASHES = {
    "data/preprocessing.py": "cd8060c95e0db2e8fe673bceb5004697c2376ada3da835f7adfb700e49cf7295",
    "data/dataset.py": "026c6834a8ae80192a323e1caa85bbc354e16d96ee78ee836937f0c37d86f8ae",
    "data/utils.py": "0901c75ed31a5ab00f1a1e50808765e7d461025fad503a6b4fdb1340ff5c8c7c",
    "settings.py": "69c6e4d78a283a6bcf066b9c877ea2a13411be857a48d38042de434e459b28e6",
    "api.py": "29bdb0a7faf1969ec6833e80899d2f8c18e5a3efd79250598d15dc1bf934fcf2",
    "models/wav2sleep.py": "800347f169cf05cbdf2bc135453fe9b86b9505ee4400ff1d5fa134af2ea45247",
    "models/blocks.py": "ee542b3ff394071cde2d3fb542dadb3b204c8f31ed557d9a298e0743bf0ee5ea",
    "models/utils.py": "8582074e870b30a5362fa6fd5533284a6a203b4a98b9065b79289112ef926082",
    "data/normalization.py": "c4cde9bd650894fe6d1b087d073b80921583cf2313824d27b0dd8e0c5a81e49a",
}
MODEL_HASHES = {
    "config.yaml": "b92f4e26f3290f5207b53be343d82a4e338968b54782718f13429e800f114509",
    "state_dict.pth": "ea6fb4410315cf6cce406fe1ffd44cba83e8dc69be6a69101aff62cc2cbee0bc",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def padded_hours(n_epochs):
    if not isinstance(n_epochs, int) or n_epochs < 1:
        raise ValueError("Positive integer epoch count required.")
    return max(10, math.ceil(n_epochs / 120))


class ModelRuntime:
    def __init__(self, model_dir, *, device="cpu", threads=4, seed=20261130):
        import numpy as np
        import torch
        import wav2sleep
        import yaml
        from wav2sleep.settings import COLS_TO_SAMPLES_PER_EPOCH, INTEGER_LABEL_MAPS

        package_root = Path(wav2sleep.__file__).parent
        model_dir = Path(model_dir)
        for base, expected in ((package_root, SOURCE_HASHES), (model_dir, MODEL_HASHES)):
            for name, wanted in expected.items():
                if digest(base / name) != wanted:
                    raise ValueError(f"Pinned source/checkpoint hash mismatch: {name}")
        config = yaml.safe_load((model_dir / "config.yaml").read_text())
        if (config["num_classes"] != 4 or config["sequence_mixer"]["causal"]
                or config["signal_encoders"]["causal"]
                or INTEGER_LABEL_MAPS[4] != {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}
                or COLS_TO_SAMPLES_PER_EPOCH["PPG"] != 1024):
            raise ValueError("Unexpected model classes, normalization mode or sampling grid.")
        torch.set_num_threads(threads)
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.use_deterministic_algorithms(True)
        self.model = wav2sleep.load_model(str(model_dir), device=device).eval()
        if "PPG" not in self.model.valid_signals:
            raise ValueError("Checkpoint does not accept PPG.")
        self.device = device
        self.report = dict(python=sys.version, executable=sys.executable, device=device, threads=threads, seed=seed,
                           packages={d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]},
                           source_commit=SOURCE_COMMIT, source_hashes=SOURCE_HASHES,
                           model_revision=MODEL_REVISION, model_hashes=MODEL_HASHES,
                           class_order=["Wake", "Light", "Deep", "REM"], normalization="upstream noncausal global z-score after padding")

    def infer(self, input_path, output_path, n_epochs):
        import numpy as np
        import pandas as pd
        import torch
        from wav2sleep.data.dataset import ParquetDataset
        from wav2sleep.data.preprocessing import process_waveform_dataframe

        hours = padded_hours(n_epochs)
        frame = pd.read_parquet(input_path)
        if list(frame.columns) != ["PPG"] or isinstance(frame.index, pd.DatetimeIndex):
            raise ValueError("Worker input requires PPG and elapsed-second numeric index.")
        if (frame.empty or not np.isfinite(frame.PPG).all() or frame.PPG.nunique() < 2
                or not frame.index.is_monotonic_increasing or frame.index.has_duplicates):
            raise ValueError("Invalid worker waveform.")
        processed = process_waveform_dataframe(frame, ["PPG"], max_length_hours=hours)
        with TemporaryDirectory(prefix="wav2sleep-") as temporary:
            parquet = Path(temporary) / "processed.parquet"
            processed.to_parquet(parquet)
            dataset = ParquetDataset([str(parquet)], ["PPG"], num_classes=4,
                                     require_labels=False, max_length_hours=hours, causal=False)
            tensors, _ = dataset[0]
            with torch.inference_mode():
                logits = self.model({k: v.unsqueeze(0).to(self.device) for k, v in tensors.items()})
                if tuple(logits.shape) != (1, hours * 120, 4):
                    raise ValueError("Unexpected model output length.")
                probabilities = logits.softmax(dim=-1)[0, :n_epochs].cpu().numpy()
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
            raise ValueError("Invalid output probabilities.")
        pd.DataFrame(probabilities, columns=["p_wake", "p_light", "p_deep", "p_rem"]).to_parquet(output_path, index=False)
        return dict(n_epochs=n_epochs, padded_hours=hours)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            runtime = ModelRuntime(args.model_dir, device=args.device, threads=args.threads, seed=args.seed)
        print(json.dumps({"ok": True, "report": runtime.report}), flush=True)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return 1
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("command") == "close":
                break
            with redirect_stdout(sys.stderr):
                result = runtime.infer(request["input_path"], request["output_path"], request["n_epochs"])
            print(json.dumps({"ok": True, **result}), flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
