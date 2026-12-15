"""Standalone process using the pinned DREAMT SleepNet source and checkpoint.

Only stdlib imports run in the calling environment. No downloads or installs.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import sys
import traceback

SOURCE_COMMIT = "5fad27fc1d9f62e7936b69b6fc94ede8c58fdfd0"
SOURCE_TREE_SHA256 = "bd593cf14ddf416f63659dd745865a9bffd5f8bf7a04fd9118d0fbe488e0f291"
WEIGHTS_SHA256 = "793cb9e7966ae45c0a0149293c76a153a1c8746dc6576cdf77e1f9fede2fdde6"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_sources(repo, weights):
    repo = Path(repo).resolve()
    paths = sorted([repo / "hubconf.py", *[p for p in (repo / "src/asleep").rglob("*")
                                          if p.suffix in {".py", ".yaml"}]])
    h = hashlib.sha256()
    for path in paths:
        h.update(path.relative_to(repo).as_posix().encode() + b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\0")
    if h.hexdigest() != SOURCE_TREE_SHA256 or digest(weights) != WEIGHTS_SHA256:
        raise ValueError("SleepNet source/checkpoint differs from the pinned DREAMT model.")
    return dict(source_commit=SOURCE_COMMIT, source_tree_sha256=SOURCE_TREE_SHA256,
                weights_sha256=WEIGHTS_SHA256, python=sys.version, executable=sys.executable,
                packages={d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]})


class Runtime:
    def __init__(self, repo, weights, device):
        # Import the verified local source, including the model's local hubconf.
        sys.path.insert(0, str(Path(repo) / "src"))
        import numpy as np
        import torch
        from hydra import compose, initialize_config_dir
        from asleep.sleepnet import setup_cnn

        torch.manual_seed(42)
        np.random.seed(42)
        torch.set_num_threads(4)
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable.")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS requested but unavailable.")
        with initialize_config_dir(config_dir=str(Path(repo) / "src/asleep/conf"), version_base=None):
            self.cfg = compose("config_eval", overrides=["deployment=true", "data=deployment", "model=cnn_lstm_eval"])
        # Process one continuous sequence per batch to bound memory. CPU means CPU.
        self.cfg.model.batch_size = 1
        self.device = device
        self.model = setup_cnn(self.cfg, device, str(weights), local_repo_path=str(repo)).eval()

    def infer(self, input_path, output_path):
        import numpy as np
        import torch
        from asleep.sleepnet import setup_dataset, forward_batches, align_output

        with np.load(input_path, allow_pickle=False) as data:
            x, pid = data["x"], data["pid"]
        if (x.ndim != 3 or x.shape[1:] != (3, 900) or len(x) != len(pid)
                or not len(x) or not np.isfinite(x).all()):
            raise ValueError("SleepNet input must contain finite (epochs, 3, 900) data.")
        loader = setup_dataset(x, pid, self.cfg)
        with torch.inference_mode():
            labels, returned_pid, probabilities = forward_batches(self.model, loader, self.device)
        labels = align_output(labels, pid, returned_pid)
        probabilities = align_output(probabilities, pid, returned_pid)
        if (probabilities.shape != (len(x), 5) or not np.isfinite(probabilities).all()
                or not np.isin(labels, range(5)).all()
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
            raise ValueError("Invalid SleepNet output.")
        np.savez(output_path, labels=labels, probabilities=probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--weights-path", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        report = check_sources(args.source_repo, args.weights_path)
        report.update(device=args.device, seed=42, threads=4,
                      sequence_policy="caller-supplied independent sequences")
        if args.check_only:
            print(json.dumps(report))
            return 0
        with redirect_stdout(sys.stderr):
            runtime = Runtime(args.source_repo, args.weights_path, args.device)
        print(json.dumps({"ok": True, "report": report}), flush=True)
        for line in sys.stdin:
            request = json.loads(line)
            if request.get("command") == "close":
                break
            try:
                with redirect_stdout(sys.stderr):
                    runtime.infer(request["input_path"], request["output_path"])
                print(json.dumps({"ok": True}), flush=True)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
