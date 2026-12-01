"""Pinned SQA-PhysMD inference adapted from the reviewed Wearanize+ workflow.

PhysioKit model assets retain their MIT notice (licenses/physiokit-LICENSE.txt).
Native PPG timing is unchanged; resampling is confined to model input.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
from scipy import signal


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

UPSTREAM_REPO = "PhysiologicAILab/PhysioKit"


UPSTREAM_COMMIT = "b15f4d79980d3934f1be752897702d3c8399908e"


SQA_PREFIX = "src/PhysioKit2/sqa/"


ASSET_HASHES = {
    "LICENSE": "e3e58f8e0590bc42b60fc9e2df953a6519e9e14097fb6319145096586c7689f6",
    SQA_PREFIX + "model/SQAPhysMD.py": "7e7d540025ffcb9d541219545bb668578bbdea30d2859008eba15ebc241a8552",
    SQA_PREFIX + "config/SQAPhysMD.json": "8edaa76423e6e20452870b389e6e32fada3203278a515620fc4f7e4001d2365d",
    SQA_PREFIX + "ckpt/SQAPhysMD.pth": "bdb05375e6e66f1fd62bc808078af51175803f4b26147bf58271101627632591",
    SQA_PREFIX + "inference_thread.py": "ba2b95b314984649ffbf4954bb2e3b209c4b919b2aede3a778577d1d2192c7aa",
    SQA_PREFIX + "inference.py": "16d5183270035b9f77489ac5e6445a2d45be9a0b433fbedba14a04d43a9f5229",
}


def ensure_model_assets(root, progress=print):
    """Download once from an immutable revision; verify every cached asset."""
    folder = Path(root).expanduser().resolve() / UPSTREAM_COMMIT
    for relative, expected in ASSET_HASHES.items():
        path = folder / relative
        if not path.exists():
            progress(f"Downloading SQA-PhysMD asset: {relative}")
            url = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}/{relative}"
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Downloaded asset checksum mismatch: {relative}")
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(path.suffix + ".part")
            partial.write_bytes(content)
            partial.replace(path)
        if sha256(path) != expected:
            raise ValueError(f"Cached SQA-PhysMD asset was changed: {path}")
    return folder


def load_released_model(asset_directory):
    """Load all inference weights, allowing only the known training-only head.

    The release's GUI uses strict=False. Here the unused contrastive projector
    is explicitly removed, the missing NON-TRAINABLE bias is fixed to its
    upstream value of 1, and the resulting inference model is loaded strictly.
    """
    import torch

    base = Path(asset_directory) / SQA_PREFIX
    spec = importlib.util.spec_from_file_location("_wearanize_sqaphysmd_upstream", base / "model/SQAPhysMD.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((base / "config/SQAPhysMD.json").read_text())
    model = module.Model(torch.device("cpu"), config)
    checkpoint = torch.load(base / "ckpt/SQAPhysMD.pth", map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    expected = model.state_dict()
    missing, extra = set(expected) - set(state), set(state) - set(expected)
    permitted_extra = {
        "proj.proj.0.weight", "proj.proj.0.bias", "proj.proj.1.weight", "proj.proj.1.bias",
        "proj.proj.1.running_mean", "proj.proj.1.running_var", "proj.proj.1.num_batches_tracked",
        "proj.proj.2.weight", "proj.proj.2.bias",
    }
    if missing != {"sqa_head.bias1"} or extra != permitted_extra:
        raise ValueError(f"Unexpected checkpoint/model mismatch: missing={missing}; extra={extra}")
    if model.sqa_head.bias1.requires_grad or expected["sqa_head.bias1"].item() != 1:
        raise ValueError("The upstream fixed bias changed")
    inference_state = {key: state[key] if key in state else value for key, value in expected.items()}
    model.load_state_dict(inference_state, strict=True)
    model.eval()
    report = {"all_inference_weights_loaded": True, "strict_load_after_explicit_adaptation": True,
              "discarded_training_only_keys": sorted(extra), "fixed_nontrainable_bias": 1.0,
              "n_parameters": sum(p.numel() for p in model.parameters())}
    return model, config, report


def _regular_grid(times):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all():
        raise ValueError("Need at least two finite synchronized timestamps")
    dt = float((times[-1] - times[0]) / (len(times) - 1))
    if dt <= 0 or not np.allclose(np.diff(times), dt, atol=2e-8, rtol=1e-5):
        raise ValueError("PPG must have a regular affine-corrected grid; split timestamp gaps before inference")
    return dt


def _window_starts(n_samples, window_samples, step_samples):
    if n_samples < window_samples:
        raise ValueError("Recording is shorter than the released model's 10-second context")
    starts = np.arange(0, n_samples - window_samples + 1, step_samples, dtype=int)
    # Include the tail with a full end-aligned window; never stretch a short tail.
    if starts[-1] != n_samples - window_samples:
        starts = np.r_[starts, n_samples - window_samples]
    return starts


def infer_quality(values, times, model, config, *, step_s=5.0, seed=0, progress=print):
    """Run single-window inference and map predictions to the ORIGINAL grid.

    Copy preprocessing follows PhysioKit's live path: causal 2nd-order
    Butterworth 0.5-2.5 Hz, FFT resampling to 300 points/10 seconds, and per-window
    [-1, 1] normalization. Context and hop use the corrected effective rate.
    Overlap scores are averaged BEFORE applying any display threshold.
    """
    import torch

    values, times = np.asarray(values, dtype=float), np.asarray(times, dtype=float)
    if values.ndim != 1 or len(values) != len(times):
        raise ValueError("PPG values and timestamps must be equal-length vectors")
    dt = _regular_grid(times)
    window_s = float(config["data"]["window_len_sec"])
    if not np.isfinite(step_s) or not 0 < step_s <= window_s:
        raise ValueError("step_s must be positive and no longer than the model context")
    n_model = int(window_s * config["data"]["target_fs"])
    n_window, n_step = round(window_s / dt), max(1, round(step_s / dt))
    starts = _window_starts(len(values), n_window, n_step)
    filtered = np.full(len(values), np.nan)
    finite = np.isfinite(values)
    # Filter each finite portion independently. A missing sample cannot poison
    # the remainder of the recording or be silently interpolated.
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False]))
    sos = signal.butter(2, [.5, 2.5], btype="bandpass", fs=1 / dt, output="sos")
    for left, right in edges.reshape(-1, 2):
        filtered[left:right] = signal.sosfilt(sos, values[left:right])
    score_sum = np.zeros(len(values), dtype=np.float64)
    counts = np.zeros(len(values), dtype=np.uint16)
    invalid = ~finite
    rows = []
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(seed)
            for number, left in enumerate(starts):
                right = int(left + n_window)
                raw, segment = values[left:right], filtered[left:right]
                status = "ok"
                if not np.isfinite(segment).all():
                    status = "nonfinite_input_window"
                elif np.ptp(raw) <= 1e-12:
                    status = "flat_input_window"
                    invalid[left:right] = True
                if status == "ok":
                    resampled = signal.resample(segment, n_model)
                    amplitude = np.ptp(resampled)
                    if not np.isfinite(resampled).all() or amplitude <= 1e-12:
                        status = "degenerate_model_input"
                if status == "ok":
                    normalized = 2 * (resampled - resampled.min()) / amplitude - 1
                    tensor = torch.from_numpy(normalized.astype(np.float32))[None, None, :]
                    # Single-window batches preserve the release's global-min
                    # normalization in its attention head (batch-dependent).
                    _, artifact = model(tensor)
                    artifact = artifact.detach().cpu().numpy().reshape(-1)
                    if len(artifact) != n_model or not np.isfinite(artifact).all():
                        raise ValueError("Nonfinite or incorrectly sized SQA-PhysMD output")
                    if artifact.min() < 0 or artifact.max() > 1:
                        raise ValueError("Model sigmoid output outside [0, 1]")
                    # scipy.resample puts model point j at native position
                    # j*n_window/n_model. Map to exact original sample indices.
                    mapped = np.interp(np.arange(n_window) * n_model / n_window,
                                       np.arange(n_model), artifact)
                    score_sum[left:right] += mapped
                    counts[left:right] += 1
                    mean_score = float(artifact.mean())
                else:
                    mean_score = np.nan
                rows.append({"window_number": number, "start_sample": int(left), "stop_sample": right,
                             "start_s": float(times[left]), "end_s": float(times[right-1] + dt),
                             "mean_artifact_score": mean_score, "status": status})
                if number == 0 or (number+1) % 500 == 0 or number+1 == len(starts):
                    progress(f"SQA-PhysMD: {number+1:,}/{len(starts):,} windows")
    finally:
        torch.set_num_threads(old_threads)
    scores = np.full(len(values), np.nan, dtype=np.float32)
    np.divide(score_sum, counts, out=scores, where=counts > 0, casting="unsafe")
    scores[invalid] = np.nan
    samples = pd.DataFrame({"time_s": times, "artifact_score": scores, "quality_score": 1-scores,
                            "n_predictions": counts, "invalid_input": invalid})
    return samples, pd.DataFrame(rows)


def load_sqa(cache_directory):
    """Load the frozen CPU model, downloading checksum-verified assets once."""
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise ImportError("ACC+SQA HRV requires the hrv-sqa extra: uv sync --locked --extra hrv-sqa") from exc
    assets = ensure_model_assets(cache_directory)
    model, config, report = load_released_model(assets)
    return model, config, report
