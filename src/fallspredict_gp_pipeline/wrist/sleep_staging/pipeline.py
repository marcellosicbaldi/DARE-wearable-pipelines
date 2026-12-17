"""GP folder matching and entry points; model code remains in the shared core."""
from pathlib import Path
import json
import pandas as pd

from dare_wearables.wrist.sleep_staging.diary import load_diary_windows, subject_token
from dare_wearables.wrist.sleep_staging import pipeline as core


def build_inventory(config):
    if not config.input_root.is_dir():
        raise FileNotFoundError(f"Missing PPG input root: {config.input_root}")
    inventory = load_diary_windows(config.diary_csv_path, visits=config.visits, timezone=config.timezone,
                                   subject_col=config.diary_subject_col, visit_col=config.diary_visit_col,
                                   start_col=config.diary_start_col, end_col=config.diary_end_col,
                                   max_window_hours=config.max_window_hours)
    folders = {}
    for folder in config.input_root.iterdir():
        if folder.is_dir() and folder.name.isdigit():
            token = subject_token(folder.name)
            if token in folders:
                raise ValueError("Multiple source folders normalize to the same participant ID.")
            folders[token] = folder
    inventory["ppg_path"] = [str(folders.get(row.subject, config.input_root / row.subject) /
                                  row.visit / config.sensor / "ppg.parquet")
                              for row in inventory.itertuples(index=False)]
    missing = inventory.eligible & ~inventory.ppg_path.map(lambda p: Path(p).is_file())
    inventory.loc[missing, ["eligible", "reason"]] = [False, "missing_ppg_file"]
    if config.participant_ids:
        selection = {subject_token(p) for p in config.participant_ids}
        outside = ~inventory.subject.isin(selection)
        inventory.loc[outside, ["eligible", "reason"]] = [False, "outside_participant_selection"]
    if config.recruitment_tracker_path is not None:
        from dare_wearables.wrist.data_io.recording_window import recording_window
        from dare_wearables.common.output_state import signature
        for index, row in inventory.loc[inventory.eligible].iterrows():
            acc = Path(row.ppg_path).with_name("acc.parquet")
            window = recording_window(acc, config.recruitment_tracker_path, subject=row.subject, visit=row.visit)
            left, right = max(row.diary_start, window.start), min(row.diary_end, window.end)
            inventory.loc[index, "protocol_window"] = json.dumps(window.to_dict(), sort_keys=True)
            inventory.loc[index, "protocol_acc_identity"] = signature({}, [acc])
            inventory.loc[index, "analysis_start"] = left
            inventory.loc[index, "analysis_end"] = right
            if left >= right:
                inventory.loc[index, ["eligible", "reason"]] = [False, "outside_protocol_window"]
            else:
                inventory.loc[index, "duration_hours"] = (right-left).total_seconds()/3600
    return inventory


def preflight(config):
    return core.preflight(config.to_dict())


def run_wav2sleep(config, *, run_dir=None, participants=None, progress=print):
    inventory = build_inventory(config)
    return core.run_batch(inventory, config.to_dict(), run_dir=run_dir, participants=participants,
                          source_files=[*Path(__file__).parent.glob("*.py"),
                              Path(core.__file__).parents[1] / "data_io/recording_window.py"], progress=progress)
