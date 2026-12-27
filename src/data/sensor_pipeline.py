"""Stage 3 — Sensor Data Ingestion, Cleaning, Provenance & PINN Loss Module.

Enforces explicit data provenance so CFD-derived or synthetic records are NEVER
silently labelled as real experimental turbine sensor measurements:
  - "real_sensor"    : physical instrumentation reading from hardware
  - "cfd_reference"  : simulation output (e.g., NASA EEE-HPT SURFDATA.plt)
  - "synthetic_test" : generated solely for pipeline/unit testing

All physical coordinates are in metres [m], time in seconds [s], temperature
in Kelvin [K], and pressure in Pascals [Pa].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch

DataProvenance = Literal["real_sensor", "cfd_reference", "synthetic_test"]
ALLOWED_PROVENANCE = ("real_sensor", "cfd_reference", "synthetic_test")
REQUIRED_COLUMNS = (
    "sensor_id",
    "blade_row",
    "x_m",
    "y_m",
    "z_m",
    "temperature_K",
    "timestamp_s",
    "provenance",
)


@dataclass(frozen=True)
class SensorCleaningConfig:
    """Configurable physical plausibility bounds & outlier thresholds."""

    temp_min_K: float = 150.0
    temp_max_K: float = 2500.0
    pressure_min_Pa: float = 1.0e3
    pressure_max_Pa: float = 5.0e7
    min_uncertainty_K: float = 0.05
    default_temp_uncertainty_K: float = 2.0
    outlier_mad_z_thresh: float = 4.5
    allowed_rows: tuple[str, ...] = ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2")


def validate_and_clean_sensors(
    df: pd.DataFrame,
    cfg: SensorCleaningConfig | None = None,
    require_real_sensors: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean sensor DataFrame with strict provenance, range, duplicate, and MAD outlier checks."""
    cfg = cfg or SensorCleaningConfig()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Sensor dataset missing required columns: {missing}")

    stats = {
        "input_rows": int(len(df)),
        "dropped_invalid_provenance": 0,
        "dropped_invalid_blade_row": 0,
        "dropped_missing_or_nonfinite": 0,
        "dropped_out_of_range": 0,
        "dropped_duplicates": 0,
        "flagged_outliers": 0,
        "output_rows": 0,
    }

    work = df.copy()
    work = work.replace([np.inf, -np.inf], np.nan)

    # 1. Provenance check (hard gate prevents mislabelling CFD/synthetic as real)
    valid_prov = work["provenance"].isin(ALLOWED_PROVENANCE)
    stats["dropped_invalid_provenance"] = int((~valid_prov).sum())
    work = work[valid_prov].copy()

    if require_real_sensors:
        non_real = work["provenance"] != "real_sensor"
        if bool(non_real.any()):
            bad = sorted(work.loc[non_real, "provenance"].unique().tolist())
            raise ValueError(
                f"require_real_sensors=True rejected non-real provenance values: {bad}. "
                "CFD or synthetic records must NOT be used for experimental sensor validation."
            )

    # 2. Blade row check
    valid_row = work["blade_row"].isin(cfg.allowed_rows)
    stats["dropped_invalid_blade_row"] = int((~valid_row).sum())
    work = work[valid_row].copy()

    # 3. Missing / non-finite required numeric columns
    num_req = ["x_m", "y_m", "z_m", "temperature_K", "timestamp_s"]
    for col in num_req:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    finite_mask = work[num_req].notna().all(axis=1) & work["sensor_id"].notna()
    stats["dropped_missing_or_nonfinite"] = int((~finite_mask).sum())
    work = work[finite_mask].copy()

    # 4. Physical plausibility range checks
    range_mask = (work["temperature_K"] >= cfg.temp_min_K) & (work["temperature_K"] <= cfg.temp_max_K)
    if "pressure_Pa" in work.columns:
        work["pressure_Pa"] = pd.to_numeric(work["pressure_Pa"], errors="coerce")
        p_ok = work["pressure_Pa"].isna() | (
            (work["pressure_Pa"] >= cfg.pressure_min_Pa) & (work["pressure_Pa"] <= cfg.pressure_max_Pa)
        )
        range_mask = range_mask & p_ok
    stats["dropped_out_of_range"] = int((~range_mask).sum())
    work = work[range_mask].copy()

    # 5. Deduplicate (sensor_id, timestamp_s)
    before_dup = len(work)
    work = work.drop_duplicates(subset=["sensor_id", "timestamp_s"], keep="last").reset_index(drop=True)
    stats["dropped_duplicates"] = int(before_dup - len(work))

    # 6. Uncertainty column (defaults documented explicitly)
    if "temp_uncertainty_K" not in work.columns:
        work["temp_uncertainty_K"] = cfg.default_temp_uncertainty_K
    else:
        work["temp_uncertainty_K"] = pd.to_numeric(work["temp_uncertainty_K"], errors="coerce").fillna(
            cfg.default_temp_uncertainty_K
        )
    work["temp_uncertainty_K"] = np.maximum(work["temp_uncertainty_K"].astype(np.float64), cfg.min_uncertainty_K)

    # 7. Robust MAD-based outlier flagging per blade row (flag, never silently delete)
    is_outlier = np.zeros(len(work), dtype=bool)
    for rname in cfg.allowed_rows:
        idx = work.index[work["blade_row"] == rname]
        if len(idx) >= 5:
            vals = work.loc[idx, "temperature_K"].to_numpy(dtype=np.float64)
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            if mad > 1e-9:
                mod_z = 0.6745 * np.abs(vals - med) / mad
                is_outlier[idx.to_numpy()] = mod_z > cfg.outlier_mad_z_thresh
    work["is_outlier"] = is_outlier
    stats["flagged_outliers"] = int(is_outlier.sum())
    stats["output_rows"] = int(len(work))
    return work, stats


def sensors_to_tensors(
    df_clean: pd.DataFrame, exclude_outliers: bool = True, device: str = "cpu"
) -> dict[str, torch.Tensor]:
    """Convert cleaned sensor DataFrame to aligned PyTorch tensors."""
    sub = df_clean[~df_clean["is_outlier"]] if exclude_outliers and "is_outlier" in df_clean.columns else df_clean
    if len(sub) == 0:
        raise ValueError("No valid sensor rows remain after filtering.")
    coords = torch.tensor(sub[["x_m", "y_m", "z_m", "timestamp_s"]].values, dtype=torch.float32, device=device)
    temp_k = torch.tensor(sub["temperature_K"].values, dtype=torch.float32, device=device)
    sigma_k = torch.tensor(sub["temp_uncertainty_K"].values, dtype=torch.float32, device=device)
    out = {"coords": coords, "temperature_K": temp_k, "temp_uncertainty_K": sigma_k}
    if "pressure_Pa" in sub.columns and sub["pressure_Pa"].notna().all():
        out["pressure_Pa"] = torch.tensor(sub["pressure_Pa"].values, dtype=torch.float32, device=device)
    return out


def uncertainty_weighted_sensor_loss(
    T_pred_K: torch.Tensor,
    T_obs_K: torch.Tensor,
    sigma_K: torch.Tensor,
    min_sigma_K: float = 0.05,
) -> torch.Tensor:
    """Inverse-variance weighted normalized MSE: mean(((T_pred - T_obs) / sigma)^2)."""
    denom = torch.clamp(sigma_K.reshape(-1), min=min_sigma_K)
    resid = (T_pred_K.reshape(-1) - T_obs_K.reshape(-1)) / denom
    return torch.mean(resid ** 2)
