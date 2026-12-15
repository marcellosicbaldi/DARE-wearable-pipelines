"""Recording-specific interpretation of McRoberts clocks under the study policy.

Italian civil time at setup selects ONE fixed offset for the whole recording.
Recording-start proxies and the study assumption remain explicit in provenance.
Raw packet defects/restarts are handled independently by timestamp_quality.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dare_wearables.common.output_state import _digest
from dare_wearables.common.time import UncertainTimeError, instant
from .timestamp_quality import HEADER, packet_bounds

CLOCK_POLICY = "italian-setup-fixed-v1"
ASSUMPTION = "Study assumption: Italian time at setup, then a fixed device-clock offset."


def clock_configuration(options):
    """Content identity for caches and frozen runs, even at an unchanged path."""
    return {"clock_policy": CLOCK_POLICY, "options": asdict(options),
            "setup_manifest_sha256": _digest(options.setup_manifest) if options.setup_manifest else None}


def _identity(source):
    stat = source.stat()
    return {"source": str(source.resolve()), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _initial_sample(source):
    # Always inspect the FILE start, including for a bounded read after DST.
    with source.open("rb") as stream:
        for packet_id in range(64):
            raw = stream.read(512)
            if not raw:
                break
            if len(raw) != 512:
                raise UncertainTimeError("Incomplete initial OMX sector.")
            if raw[1:2] not in (b"a", b"g"):
                continue
            h = np.frombuffer(raw, dtype=HEADER)
            if (h["type"][0] != b"d" or h["length"][0] != 508
                    or not 1 <= int(h["count"][0]) <= 80 or h["packing"][0] != 0x32
                    or int(np.frombuffer(raw, dtype="<u2").sum()) % 65536):
                raise UncertainTimeError("Invalid first sensor packet; inspect the packet/clock anomaly before processing.")
            starts, _, _ = packet_bounds(h)
            anchor = pd.Timestamp(int(starts[0]))
            if anchor.year == 2000:
                raise UncertainTimeError("Year-2000 initial clock/reset cannot serve as a setup proxy.")
            return anchor.isoformat(), {"file_packet": packet_id, "stream": raw[1:2].decode(),
                "packet_sha256": hashlib.sha256(raw).hexdigest(), "checksum_valid": True}
    raise UncertainTimeError("No valid initial sensor anchor in the first 64 packets; supply a setup manifest.")


def _manifest_entry(source, options):
    manifest_path = Path(options.setup_manifest)
    data = json.loads(manifest_path.read_text())
    if data.get("schema") != 1 or not isinstance(data.get("recordings"), list):
        raise ValueError("Setup manifest requires schema=1 and a recordings list.")
    identities = []
    for row in data["recordings"]:
        if not isinstance(row, dict) or not isinstance(row.get("source"), str) or not Path(row["source"]).is_absolute():
            raise ValueError("Every setup entry needs an absolute source path.")
        identities.append(str(Path(row["source"]).resolve()))
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate source entries in setup manifest.")
    matches = [r for r, p in zip(data["recordings"], identities) if p == str(source.resolve())]
    if not matches:
        raise UncertainTimeError("Recording missing from explicit setup manifest; no proxy fallback applied.")
    row = matches[0]
    current = _identity(source)
    for name in ("size_bytes", "mtime_ns"):
        if row.get(name) != current[name]:
            raise UncertainTimeError(f"Setup manifest source identity mismatch: {name}.")
    if row.get("source_sha256") is not None and row["source_sha256"] != _digest(source):
        raise UncertainTimeError("Setup manifest source SHA-256 mismatch.")
    if not isinstance(row.get("setup_source"), str) or not row["setup_source"].strip():
        raise ValueError("Setup manifest needs a setup_source description.")
    if not isinstance(row.get("setup_time"), str):
        raise ValueError("Setup manifest needs an ISO setup_time.")
    if row["setup_source"] == "recording_start_proxy" and not options.allow_recording_start_proxy:
        raise UncertainTimeError("Recording-start proxy disabled, including proxy entries in a manifest.")
    return row


def resolve_recording_clock(source, options):
    """Return fixed-offset reader options and a provenance record, without repair."""
    options.validate()
    source = Path(source).resolve()
    config = clock_configuration(options)
    if options.clock_basis != "italian_setup_fixed":
        return options, {"requested_basis": options.clock_basis, "configuration": config}
    identity = _identity(source)
    initial, context = _initial_sample(source)
    if options.setup_manifest:
        row = _manifest_entry(source, options)
        setup, origin = row["setup_time"], row["setup_source"]
    else:
        if not options.allow_recording_start_proxy:
            raise UncertainTimeError("Setup metadata required: provide setup_manifest or explicitly allow a recording-start proxy.")
        setup = initial
        origin = "recording_start_proxy"
    # A naive setup anchor is Italian civil time. Folds/nonexistent times require
    # an explicit aware setup instant; they are never inferred from packet order.
    utc_setup = instant(setup, naive_zone="Europe/Rome", role="McRoberts setup anchor")
    if pd.isna(utc_setup):
        raise UncertainTimeError("Unknown setup instant.")
    if utc_setup.tz_convert("Europe/Rome").year == 2000:
        raise UncertainTimeError("Year-2000 setup/reset needs separate clock investigation.")
    local_setup = utc_setup.tz_convert("Europe/Rome")
    offset = int(local_setup.utcoffset().total_seconds() // 60)
    if offset not in (60, 120):
        raise UncertainTimeError("Setup anchor is outside the supported Italian study clock offsets.")
    first_utc = pd.Timestamp(initial).tz_localize("UTC") - pd.Timedelta(minutes=offset)
    if utc_setup > first_utc:
        raise UncertainTimeError("Setup instant is after the first recorded sample under the selected offset.")
    if origin == "recording_start_proxy" and pd.Timestamp(setup).tz_localize(None) != pd.Timestamp(initial):
        raise UncertainTimeError("Manifest recording-start proxy does not match the first source sample.")
    if _identity(source) != identity or clock_configuration(options) != config:
        raise UncertainTimeError("Clock inputs changed during setup resolution.")
    provenance = {"clock_policy": CLOCK_POLICY, "requested_basis": options.clock_basis,
        "basis_status": "assumed_study_policy", "assumption": ASSUMPTION,
        "setup_source": origin, "setup_time_input": setup, "setup_instant_utc": utc_setup.isoformat(),
        "proxy_assumption": "Setup and recording start lie in the same Italian UTC-offset period."
                            if origin == "recording_start_proxy" else None,
        "setup_rome": local_setup.isoformat(), "utc_offset_minutes": offset,
        "source_identity": identity, "configuration": config,
        "initial_packet": context, "offset_applies_to": "entire recording, including bounded reads and counter restarts"}
    return replace(options, clock_basis="fixed_offset", utc_offset_minutes=offset,
                   clock_evidence=f"{ASSUMPTION} Setup source: {origin}.", setup_manifest=None), provenance


def protect_output_root(root, options, *, bronze_root):
    """Claim a fresh UTC output root or verify its existing clock policy.

    Prevents a changed default from writing into completed legacy silver roots.
    Raw ingestion functions return data only and need no output-root marker.
    """
    root, bronze = Path(root).resolve(), Path(bronze_root).resolve()
    if root == bronze or root in bronze.parents or bronze in root.parents:
        raise ValueError("Timestamp-normalized outputs must be separate from bronze.")
    marker = root / ".mcroberts_clock_policy.json"
    expected = {"time_basis": "UTC", "clock_configuration": clock_configuration(options)}
    if marker.is_file():
        if json.loads(marker.read_text()) != expected:
            raise ValueError("Output root uses a different clock policy; choose a new versioned root.")
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError("Existing unowned output root; choose a new versioned McRoberts output root.")
    root.mkdir(parents=True, exist_ok=True)
    with marker.open("x") as stream:
        json.dump(expected, stream, indent=2)
        stream.write("\n")
