"""Configuration shared by both wrist devices; SleepNet remains optional."""
from dataclasses import dataclass
from pathlib import Path
import math


def validate_algorithm(value):
    if value not in {"vh2015", "sleepnet"}:
        raise ValueError("sleep_wake_algorithm must be 'vh2015' or 'sleepnet'.")
    return value


@dataclass(frozen=True)
class SleepNetOptions:
    inference_python: Path | None = None
    source_repo: Path | None = None
    weights_path: Path | None = None
    device: str = "cpu"
    boundary_min_minutes: float = 5.0

    def __post_init__(self):
        if self.device not in {"cpu", "mps", "cuda"}:
            raise ValueError("SleepNet device must be cpu, mps or cuda.")
        if not math.isfinite(self.boundary_min_minutes) or self.boundary_min_minutes <= 0:
            raise ValueError("SleepNet boundary_min_minutes must be positive and finite.")
        for field in ("inference_python", "source_repo", "weights_path"):
            value = getattr(self, field)
            if value is not None:
                path = Path(value).expanduser()
                if not path.is_absolute():
                    raise ValueError(f"SleepNet {field} must be an absolute path.")
                # Resolving a venv interpreter symlink would bypass that venv.
                object.__setattr__(self, field, path if field == "inference_python" else path.resolve())

    @classmethod
    def from_mapping(cls, value=None):
        return value if isinstance(value, cls) else cls(**(value or {}))

    def require_runtime(self):
        for name in ("inference_python", "source_repo", "weights_path"):
            path = getattr(self, name)
            if path is None or not path.exists():
                raise FileNotFoundError(f"Configure an existing SleepNet {name} before inference.")
