"""Read-only loader for the verified Week 4 unified scientific benchmark summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED_KEYS = {
    "benchmark_name",
    "scientific_scope",
    "bias_convention",
    "metrics_table",
    "variance_decompositions",
    "split_integrity_checks",
}


def load_unified_benchmark_summary(project_root: Path) -> dict[str, Any]:
    """Load and schema-check ``results/validation/unified_benchmark_summary.json``."""
    summary_path = project_root / "results" / "validation" / "unified_benchmark_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            "Unified benchmark summary artifact not found (results/validation/unified_benchmark_summary.json)."
        )
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in unified benchmark summary: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("Unified benchmark summary must be a JSON object.")
    missing = sorted(REQUIRED_KEYS - set(payload.keys()))
    if missing:
        raise ValueError(f"Unified benchmark summary missing required keys: {missing}")
    if not isinstance(payload["metrics_table"], list) or len(payload["metrics_table"]) == 0:
        raise ValueError("Unified benchmark summary metrics_table must be a non-empty list.")

    # Return a clean, frontend-safe subset without exposing local absolute filesystem paths.
    return {
        "benchmark_name": payload["benchmark_name"],
        "scientific_scope": payload["scientific_scope"],
        "bias_convention": payload["bias_convention"],
        "track_2_exclusion_note": payload.get("track_2_exclusion_note"),
        "split_integrity_checks": payload["split_integrity_checks"],
        "phase9_registry_reproduction_check": payload.get("phase9_registry_reproduction_check"),
        "variance_decompositions": payload["variance_decompositions"],
        "metrics_table": payload["metrics_table"],
    }
