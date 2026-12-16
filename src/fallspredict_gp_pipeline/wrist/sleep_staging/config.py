"""Private GP paths and explicit sleep-staging settings."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import math
import re
import tomllib
from zoneinfo import ZoneInfo


def absolute_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("Configuration paths must be absolute (or start with ~).")
    # Keep the venv interpreter path: resolving its symlink loses its environment.
    return path


@dataclass(frozen=True)
class Wav2SleepConfig:
    input_root: Path
    diary_csv_path: Path
    output_root: Path
    inference_python: Path
    model_dir: Path
    visits: tuple[str, ...] = ("T0",)
    participant_ids: tuple[str, ...] = ()
    sensor: str = "Empatica"
    timezone: str = "Europe/Rome"
    ppg_timezone: str = "Europe/Rome"
    diary_subject_col: str = "subject"
    diary_visit_col: str = "visit"
    diary_start_col: str = "diary_start"
    diary_end_col: str = "diary_end"
    ppg_column: str = "ppg"
    sampling_hz: float = 64.0
    min_segment_minutes: float = 5.0
    max_window_hours: float = 24.0
    device: str = "cpu"
    threads: int = 4
    seed: int = 20261130
    recruitment_tracker_path: Path | None = None

    def __post_init__(self):
        for name in ("input_root", "diary_csv_path", "output_root", "inference_python", "model_dir"):
            object.__setattr__(self, name, absolute_path(getattr(self, name)))
        if self.recruitment_tracker_path is not None:
            object.__setattr__(self, "recruitment_tracker_path", absolute_path(self.recruitment_tracker_path))
        object.__setattr__(self, "visits", tuple(self.visits))
        object.__setattr__(self, "participant_ids", tuple(str(p) for p in self.participant_ids))
        for token in (*self.visits, self.sensor):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", token):
                raise ValueError("Sensor and visit names must be safe directory names.")
        if not self.visits or self.device not in {"cpu", "mps", "cuda"}:
            raise ValueError("Select visits and a supported device.")
        for name in ("sampling_hz", "min_segment_minutes", "max_window_hours"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        if self.threads < 1 or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid threads or seed.")
        ZoneInfo(self.timezone)
        ZoneInfo(self.ppg_timezone)

    @classmethod
    def from_toml(cls, path):
        with Path(path).expanduser().open("rb") as stream:
            data = tomllib.load(stream)
        if set(data) != {"wav2sleep"}:
            raise ValueError("Expected only the [wav2sleep] configuration section.")
        return cls(**data["wav2sleep"])

    def to_dict(self):
        return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(self).items()}
