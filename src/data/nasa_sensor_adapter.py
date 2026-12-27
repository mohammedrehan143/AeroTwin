"""Stage 3 — Real NASA Film-Cooling Sensor Ingestion Adapter & Preprocessing Pipeline.

Extends (without rewriting) src/data/sensor_pipeline.py to ingest REAL experimental
NASA Anemometry xT-probe measurements (Anemometry_data.zip, BR=1 & BR=2) using:
  - Explicit unit tagging & verified imperial -> SI conversions (psia -> Pa, lbm/ft^3 -> kg/m^3)
  - Strict per-file temperature-wire offset (z/D_temperature - z/D) verification
  - Verified right-handed coordinate transform: (X_PIV, Y_PIV, Z_PIV)_thermal = (x, z_temp, +y)_Anem
  - Explicit measured vs. derived vs. unavailable field provenance
  - Train-only SensorScaler (prevents leakage) & spatial-plane splitter
  - Direct PyTorch tensor interface for ThermalAdvectionDiffusionPINN3D

NOTE: These are real hardware measurements from the NASA flat-plate 3-hole heated
inclined film-cooling rig — NOT rotating EEE-HPT blade-mounted thermocouples.
No dimensional reference constants (D, Uinf, Tinf, Tcool) are fabricated.
"""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.models.thermal_advection_diffusion_pinn import (
    VERIFIED_WIRE_OFFSETS_D,
    anemometry_to_piv_thermal_coords,
)

# Exact physical unit conversion constants
PSIA_TO_PA = 6894.757293168
LBM_FT3_TO_KG_M3 = 16.01846337396

ALLOWED_PRESSURE_UNITS = ("psia", "Pa", "kPa")
ALLOWED_DENSITY_UNITS = ("lbm/ft^3", "kg/m^3")
ALLOWED_COORD_FRAMES = ("anemometry_xyz_over_D", "piv_XYZ_over_D")

NASA_ANEMOMETRY_FILES: tuple[tuple[str, float, str], ...] = (
    ("xTprobe centerline BR=1 - website.dat", 1.0, "centerline"),
    ("xTprobe centerline BR=2 - website.dat", 2.0, "centerline"),
    ("xTprobe xplanes BR=1 - website.dat", 1.0, "xplanes"),
    ("xTprobe xplanes BR=2 - website.dat", 2.0, "xplanes"),
)


def convert_pressure_to_pa(values: np.ndarray | pd.Series, unit: str) -> np.ndarray:
    """Strictly convert pressure values to SI Pascals; reject unknown units."""
    arr = np.asarray(values, dtype=np.float64)
    if unit == "Pa":
        return arr
    if unit == "kPa":
        return arr * 1e3
    if unit == "psia":
        return arr * PSIA_TO_PA
    raise ValueError(f"Unsupported pressure unit '{unit}'. Allowed: {ALLOWED_PRESSURE_UNITS}.")


def convert_density_to_kg_m3(values: np.ndarray | pd.Series, unit: str) -> np.ndarray:
    """Strictly convert density values to SI kg/m^3; reject unknown units."""
    arr = np.asarray(values, dtype=np.float64)
    if unit == "kg/m^3":
        return arr
    if unit == "lbm/ft^3":
        return arr * LBM_FT3_TO_KG_M3
    raise ValueError(f"Unsupported density unit '{unit}'. Allowed: {ALLOWED_DENSITY_UNITS}.")


def parse_tecplot_anemometry_dat(raw_bytes: bytes) -> tuple[list[str], pd.DataFrame]:
    """Parse ASCII Tecplot .dat xT-probe file preserving zone index & numeric rows."""
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    vars_: list[str] = []
    rows: list[list[float]] = []
    zones: list[int] = []
    in_v = False
    zone_idx = -1
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.upper().startswith("VARIABLES"):
            in_v = True
            vars_.extend(re.findall(r'"([^"]+)"', s.split("=", 1)[1]))
            continue
        if in_v and s.startswith('"'):
            vars_.extend(re.findall(r'"([^"]+)"', s))
            continue
        if s.upper().startswith("ZONE"):
            in_v = False
            zone_idx += 1
            continue
        if any(s.upper().startswith(k) for k in ("TITLE", "STRANDID", "NODES=", "DATAPACKING", "DT=", "I=", "J=", "K=", "F=")):
            continue
        parts = s.split()
        if vars_ and len(parts) == len(vars_):
            try:
                rows.append([float(v) for v in parts])
                zones.append(max(zone_idx, 0))
            except ValueError:
                continue
    if not vars_ or not rows:
        raise ValueError("Failed to parse valid Tecplot variables/rows from Anemometry file.")
    df = pd.DataFrame(rows, columns=vars_)
    df["zone_index"] = zones
    return vars_, df


def ingest_nasa_anemometry_zip(
    zip_path: Path,
    pressure_unit: str = "psia",
    density_unit: str = "lbm/ft^3",
    wire_offset_tol_d: float = 0.002,
    outlier_mad_z: float = 5.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ingest, verify, transform, unit-convert, and QC all 4 real NASA Anemometry files."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Anemometry archive not found: {zip_path}")
    if pressure_unit not in ALLOWED_PRESSURE_UNITS:
        raise ValueError(f"Invalid pressure_unit '{pressure_unit}'.")
    if density_unit not in ALLOWED_DENSITY_UNITS:
        raise ValueError(f"Invalid density_unit '{density_unit}'.")

    frames: list[pd.DataFrame] = []
    file_stats: dict[str, dict[str, Any]] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        available = set(zf.namelist())
        for member, br_val, kind in NASA_ANEMOMETRY_FILES:
            if member not in available:
                raise FileNotFoundError(f"Required member '{member}' missing from {zip_path.name}.")
            _, raw_df = parse_tecplot_anemometry_dat(zf.read(member))
            req = ["x/D", "y/D", "z/D", "z/D_temperature", "u/Uinf", "v/Uinf", "w/Uinf", "theta", "rho", "Ps", "Pt"]
            missing = [c for c in req if c not in raw_df.columns]
            if missing:
                raise ValueError(f"{member} missing required columns: {missing}")

            # Verify exact per-file probe-wire offset
            dz = raw_df["z/D_temperature"].to_numpy(dtype=np.float64) - raw_df["z/D"].to_numpy(dtype=np.float64)
            mean_dz = float(np.mean(dz))
            exp_dz = VERIFIED_WIRE_OFFSETS_D[member]
            if abs(mean_dz - exp_dz) > wire_offset_tol_d:
                raise ValueError(
                    f"Wire offset mismatch in '{member}': measured {mean_dz:.4f} D != verified {exp_dz:.4f} D."
                )

            # Drop any non-finite required measurements
            raw_num = raw_df[req].replace([np.inf, -np.inf], np.nan)
            finite_mask = raw_num.notna().all(axis=1)
            dropped_nan = int((~finite_mask).sum())
            clean_raw = raw_df[finite_mask].reset_index(drop=True)

            # Transform to verified PIV thermal coordinate frame: (x, z_temp, +y)
            xyz_piv = anemometry_to_piv_thermal_coords(
                clean_raw["x/D"].values,
                clean_raw["y/D"].values,
                clean_raw["z/D_temperature"].values,
            )

            ps_pa = convert_pressure_to_pa(clean_raw["Ps"].values, pressure_unit)
            pt_pa = convert_pressure_to_pa(clean_raw["Pt"].values, pressure_unit)
            rho_si = convert_density_to_kg_m3(clean_raw["rho"].values, density_unit)

            # Basic physical plausibility checks (ambient-to-heated air)
            phys_ok = (ps_pa > 5.0e4) & (ps_pa < 2.0e5) & (rho_si > 0.5) & (rho_si < 2.0) & (clean_raw["theta"].values > -0.25) & (clean_raw["theta"].values < 1.25)
            dropped_phys = int((~phys_ok).sum())
            clean_raw = clean_raw[phys_ok].reset_index(drop=True)
            xyz_piv = xyz_piv[phys_ok]
            ps_pa = ps_pa[phys_ok]
            pt_pa = pt_pa[phys_ok]
            rho_si = rho_si[phys_ok]

            std_df = pd.DataFrame({
                "sensor_id": [f"XT_{kind}_BR{int(br_val)}_{i:05d}" for i in range(len(clean_raw))],
                "source_file": member,
                "source_kind": kind,
                "zone_index": clean_raw["zone_index"].astype(int),
                "provenance": "real_sensor",
                "rig_geometry": "nasa_flat_plate_3hole_film_cooling",
                "coordinate_frame": "piv_XYZ_over_D",
                "BR": float(br_val),
                "X_piv": xyz_piv[:, 0],
                "Y_piv": xyz_piv[:, 1],
                "Z_piv": xyz_piv[:, 2],
                "wire_offset_D": float(mean_dz),
                "theta": clean_raw["theta"].astype(np.float64),
                "rho_kg_m3": rho_si,
                "Ps_Pa": ps_pa,
                "Pt_Pa": pt_pa,
                "u_over_Uinf": clean_raw["u/Uinf"].astype(np.float64),
                "v_over_Uinf": clean_raw["v/Uinf"].astype(np.float64),
                "w_over_Uinf": clean_raw["w/Uinf"].astype(np.float64),
                # Explicit uncertainty placeholder: NOT fabricated instrument calibration!
                "theta_uncertainty_reported": False,
                "is_derived_SI": True,
            })
            std_df["coord_uid"] = (
                std_df["BR"].astype(int).astype(str) + "_"
                + std_df["X_piv"].round(4).astype(str) + "_"
                + std_df["Y_piv"].round(4).astype(str) + "_"
                + std_df["Z_piv"].round(4).astype(str)
            )
            frames.append(std_df)
            file_stats[member] = {
                "rows_raw": int(len(raw_df)),
                "dropped_nonfinite": dropped_nan,
                "dropped_physical_range": dropped_phys,
                "rows_kept": int(len(std_df)),
                "unique_coord_uid": int(std_df["coord_uid"].nunique()),
                "measured_wire_offset_D": round(mean_dz, 5),
                "expected_wire_offset_D": exp_dz,
            }

    all_df = pd.concat(frames, ignore_index=True)

    # Non-destructive MAD outlier flag per BR on theta (flag, never silently drop real data!)
    is_outlier = np.zeros(len(all_df), dtype=bool)
    for br_val in (1.0, 2.0):
        idx = all_df.index[all_df["BR"] == br_val]
        vals = all_df.loc[idx, "theta"].to_numpy(dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        if mad > 1e-9:
            mod_z = 0.6745 * np.abs(vals - med) / mad
            is_outlier[idx.to_numpy()] = mod_z > outlier_mad_z
    all_df["is_theta_outlier"] = is_outlier

    report = {
        "archive": zip_path.name,
        "provenance": "real_sensor",
        "rig_geometry": "nasa_flat_plate_3hole_film_cooling",
        "coordinate_transform": "(X_PIV, Y_PIV, Z_PIV)_thermal = (x, z_temp, +y)_Anem",
        "units_converted": {"Ps_Pa": f"{pressure_unit} -> Pa", "Pt_Pa": f"{pressure_unit} -> Pa", "rho_kg_m3": f"{density_unit} -> kg/m^3"},
        "unavailable_metadata": ["D [m]", "Uinf [m/s]", "Tinf [K]", "Tcool [K]", "sensor_timestamp_s", "per_point_calibration_uncertainty"],
        "total_rows": int(len(all_df)),
        "unique_coord_uids": int(all_df["coord_uid"].nunique()),
        "flagged_theta_outliers": int(is_outlier.sum()),
        "per_file": file_stats,
    }
    return all_df, report


def split_sensors_by_x_plane(
    df: pd.DataFrame, x_lo: float, x_hi: float
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Leakage-free spatial-plane holdout across both centerline & xplanes."""
    if x_lo >= x_hi:
        raise ValueError("x_lo must be strictly less than x_hi.")
    is_te = (df["X_piv"] >= x_lo) & (df["X_piv"] <= x_hi)
    tr_df = df[~is_te].reset_index(drop=True)
    te_df = df[is_te].reset_index(drop=True)
    if len(tr_df) == 0 or len(te_df) == 0:
        raise ValueError(f"Empty train or test split for X_piv band [{x_lo}, {x_hi}].")
    overlap = len(set(tr_df["coord_uid"]) & set(te_df["coord_uid"]))
    if overlap > 0:
        raise RuntimeError(f"Spatial leakage detected: {overlap} duplicate coord_uids across train/test!")
    meta = {
        "band_X_piv": [float(x_lo), float(x_hi)],
        "train_rows": int(len(tr_df)),
        "test_rows": int(len(te_df)),
        "duplicate_coord_overlap": int(overlap),
    }
    return tr_df, te_df, meta


@dataclass
class SensorScaler:
    """Leakage-free scaler fitted strictly on training sensor rows only."""

    xyz_min: np.ndarray | None = None
    xyz_max: np.ndarray | None = None
    br_min: float = 1.0
    br_max: float = 2.0
    theta_mean: float = 0.0
    theta_std: float = 1.0
    fitted: bool = False

    def fit(self, df_train: pd.DataFrame) -> "SensorScaler":
        xyz = df_train[["X_piv", "Y_piv", "Z_piv"]].to_numpy(dtype=np.float64)
        self.xyz_min = xyz.min(axis=0)
        self.xyz_max = xyz.max(axis=0)
        self.br_min = float(df_train["BR"].min())
        self.br_max = float(df_train["BR"].max())
        self.theta_mean = float(df_train["theta"].mean())
        std = float(df_train["theta"].std())
        self.theta_std = std if std > 1e-12 else 1.0
        self.fitted = True
        return self

    def transform_theta(self, theta: np.ndarray | pd.Series) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("SensorScaler must be fitted on training data first.")
        return (np.asarray(theta, dtype=np.float64) - self.theta_mean) / self.theta_std

    def to_dict(self) -> dict[str, Any]:
        if not self.fitted or self.xyz_min is None or self.xyz_max is None:
            raise RuntimeError("SensorScaler is not fitted.")
        return {
            "xyz_min": self.xyz_min.tolist(),
            "xyz_max": self.xyz_max.tolist(),
            "br_min": self.br_min,
            "br_max": self.br_max,
            "theta_mean": self.theta_mean,
            "theta_std": self.theta_std,
        }


def sensors_to_thermal_pinn_tensors(
    df: pd.DataFrame, device: str = "cpu"
) -> dict[str, torch.Tensor]:
    """Convert standardized NASA sensor DataFrame into ThermalAdvectionDiffusionPINN3D inputs."""
    return {
        "xyz": torch.tensor(df[["X_piv", "Y_piv", "Z_piv"]].values, dtype=torch.float32, device=device),
        "br": torch.tensor(df["BR"].values, dtype=torch.float32, device=device),
        "theta": torch.tensor(df["theta"].values, dtype=torch.float32, device=device),
    }
