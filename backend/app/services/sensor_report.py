"""Read-only loader and schema validator for the Stage 3 sensor audit report."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

STAGE3_REPORT_REL_PATH = Path("results") / "stage3_sensors" / "stage3_sensor_audit_report.json"

_REQUIRED_TOP_LEVEL_TYPES: dict[str, type] = {
    "timestamp_utc": str,
    "stage": str,
    "preserved_stage2_checkpoints": dict,
    "ingestion_report": dict,
    "split_verification": dict,
    "train_only_scaler": dict,
    "si_thermodynamic_consistency": dict,
    "linked_stage2_independent_sensor_validation": dict,
    "verdicts": dict,
}

_REQUIRED_INGESTION_FIELDS: dict[str, type] = {
    "archive": str,
    "provenance": str,
    "rig_geometry": str,
    "coordinate_transform": str,
    "units_converted": dict,
    "unavailable_metadata": list,
    "total_rows": int,
    "unique_coord_uids": int,
    "flagged_theta_outliers": int,
    "per_file": dict,
}

_REQUIRED_PER_FILE_INT_FIELDS = (
    "rows_raw",
    "dropped_nonfinite",
    "dropped_physical_range",
    "rows_kept",
    "unique_coord_uid",
)

_REQUIRED_PER_FILE_NUM_FIELDS = (
    "measured_wire_offset_D",
    "expected_wire_offset_D",
)

_REQUIRED_SPLIT_FIELDS: dict[str, type] = {
    "band_X_piv": list,
    "train_rows": int,
    "test_rows": int,
    "duplicate_coord_overlap": int,
}

_REQUIRED_SCALER_FIELDS: dict[str, type] = {
    "xyz_min": list,
    "xyz_max": list,
    "br_min": (int, float),  # type: ignore[dict-item]
    "br_max": (int, float),  # type: ignore[dict-item]
    "theta_mean": (int, float),  # type: ignore[dict-item]
    "theta_std": (int, float),  # type: ignore[dict-item]
}

_WINDOWS_ABS_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _contains_abs_path(value: Any) -> bool:
    if isinstance(value, str):
        return value.startswith("/") or bool(_WINDOWS_ABS_PATH_RE.match(value))
    if isinstance(value, dict):
        return any(_contains_abs_path(k) or _contains_abs_path(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_contains_abs_path(item) for item in value)
    return False


def _is_bool_when_int_expected(expected: Any, val: Any) -> bool:
    return expected is int and isinstance(val, bool)


def validate_stage3_sensor_report(data: Any) -> dict[str, Any]:
    """Validate required schema and safety constraints of the Stage 3 audit JSON."""
    if not isinstance(data, dict):
        raise ValueError("Stage 3 sensor audit report must be a JSON object.")

    for key, expected_type in _REQUIRED_TOP_LEVEL_TYPES.items():
        if key not in data or not isinstance(data[key], expected_type):
            raise ValueError(f"Stage 3 sensor audit report missing or invalid field: '{key}'.")

    preserved = data["preserved_stage2_checkpoints"]
    if (
        not isinstance(preserved.get("all_unchanged"), bool)
        or not isinstance(preserved.get("before"), dict)
        or not isinstance(preserved.get("after"), dict)
    ):
        raise ValueError("Invalid 'preserved_stage2_checkpoints' schema.")

    ing = data["ingestion_report"]
    for key, expected_type in _REQUIRED_INGESTION_FIELDS.items():
        val = ing.get(key)
        if key not in ing or not isinstance(val, expected_type) or _is_bool_when_int_expected(expected_type, val):
            raise ValueError(f"Invalid 'ingestion_report.{key}' field.")

    if not ing["per_file"]:
        raise ValueError("'ingestion_report.per_file' must not be empty.")
    for fname, stats in ing["per_file"].items():
        if not isinstance(fname, str) or not isinstance(stats, dict):
            raise ValueError("Invalid entry in 'ingestion_report.per_file'.")
        for field in _REQUIRED_PER_FILE_INT_FIELDS:
            val = stats.get(field)
            if not isinstance(val, int) or isinstance(val, bool):
                raise ValueError(f"Invalid integer field 'per_file.{fname}.{field}'.")
        for field in _REQUIRED_PER_FILE_NUM_FIELDS:
            val = stats.get(field)
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise ValueError(f"Invalid numeric field 'per_file.{fname}.{field}'.")

    split = data["split_verification"]
    for key, expected_type in _REQUIRED_SPLIT_FIELDS.items():
        val = split.get(key)
        if key not in split or not isinstance(val, expected_type) or _is_bool_when_int_expected(expected_type, val):
            raise ValueError(f"Invalid 'split_verification.{key}' field.")
    if len(split["band_X_piv"]) != 2:
        raise ValueError("'split_verification.band_X_piv' must contain exactly 2 bounds.")

    scaler = data["train_only_scaler"]
    for key, expected_type in _REQUIRED_SCALER_FIELDS.items():
        val = scaler.get(key)
        if key not in scaler or not isinstance(val, expected_type) or isinstance(val, bool):
            raise ValueError(f"Invalid 'train_only_scaler.{key}' field.")
    if len(scaler["xyz_min"]) != 3 or len(scaler["xyz_max"]) != 3:
        raise ValueError("'train_only_scaler' coordinate bounds must have length 3.")

    thermo = data["si_thermodynamic_consistency"]
    if not thermo:
        raise ValueError("'si_thermodynamic_consistency' must not be empty.")
    for label, metrics in thermo.items():
        if not isinstance(metrics, dict):
            raise ValueError(f"Invalid entry in 'si_thermodynamic_consistency.{label}'.")
        for req_key in ("n", "si_linear_r2", "implied_T_pl_over_T_inf", "Ps_Pa_mean", "rho_kg_m3_mean"):
            val = metrics.get(req_key)
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise ValueError(f"Invalid metric 'si_thermodynamic_consistency.{label}.{req_key}'.")

    if not data["verdicts"] or not all(isinstance(v, str) for v in data["verdicts"].values()):
        raise ValueError("'verdicts' must be a non-empty mapping of requirement to status string.")

    if _contains_abs_path(data):
        raise ValueError("Stage 3 sensor audit report contains disallowed absolute filesystem paths.")

    return data


def load_stage3_sensor_report(project_root: Path) -> dict[str, Any]:
    """Load and validate the fixed Stage 3 sensor audit report under project_root."""
    report_path = (project_root / STAGE3_REPORT_REL_PATH).resolve()
    root_resolved = project_root.resolve()
    if root_resolved not in report_path.parents:
        raise ValueError("Invalid report path resolution.")
    if not report_path.is_file():
        raise FileNotFoundError("Stage 3 sensor audit report file is missing.")
    try:
        raw_text = report_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Stage 3 sensor audit report could not be parsed as valid JSON.") from exc
    return validate_stage3_sensor_report(payload)
