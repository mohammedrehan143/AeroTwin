"""Dedicated CPU-compatible inference service for recovered ThermalPINN v2 checkpoint."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class ThermalPINN(nn.Module):
    """Exact notebook ThermalPINN architecture (4 -> 128x5 Tanh -> 1, 66,817 params)."""

    def __init__(self, in_dim: int = 4, hidden_dim: int = 128, num_hidden_layers: int = 5, out_dim: int = 1):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PinnThermalService:
    """Strictly loads aerotwin_pinn_v2_checkpoint.pt without fallback, retraining, or mutation."""

    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = checkpoint_path
        self.device = torch.device("cpu")
        self.model: ThermalPINN | None = None
        self.model_config: dict[str, Any] | None = None
        self.scaler_params: dict[str, Any] | None = None
        self.material_params: dict[str, Any] | None = None
        self.metrics_summary: dict[str, Any] | None = None
        self.x_min: np.ndarray | None = None
        self.x_max: np.ndarray | None = None
        self.t_min: float = 0.0
        self.t_max: float = 1.0
        self.parameter_count: int = 0
        self.available: bool = False
        self.load_error: str | None = None
        self.surface_cache: dict[str, Any] | None = None
        self.row_bounds: dict[str, dict[str, list[float]]] = {}

    def initialize(self, clean_df=None) -> None:
        """Load and strictly verify ThermalPINN v2 checkpoint; never silently falls back."""
        self.available = False
        self.load_error = None
        if not self.checkpoint_path.exists():
            self.load_error = f"Checkpoint not found: {self.checkpoint_path}"
            return
        try:
            ckpt = torch.load(str(self.checkpoint_path), map_location=self.device)
            required_keys = {"model_state_dict", "model_config", "scaler_params"}
            missing_keys = required_keys - set(ckpt.keys())
            if missing_keys:
                raise ValueError(f"Checkpoint missing required keys: {sorted(missing_keys)}")

            cfg = ckpt["model_config"]
            sp = ckpt["scaler_params"]
            for k in ("x_min", "x_max", "T_min", "T_max"):
                if k not in sp:
                    raise ValueError(f"scaler_params missing key: {k}")

            net = ThermalPINN(**cfg).to(self.device, dtype=torch.float32)
            net.load_state_dict(ckpt["model_state_dict"], strict=True)
            net.eval()

            self.model = net
            self.model_config = dict(cfg)
            self.scaler_params = dict(sp)
            self.material_params = dict(ckpt.get("material_params", {}))
            self.metrics_summary = dict(ckpt.get("metrics_summary", {}))
            self.x_min = np.asarray(sp["x_min"], dtype=np.float64)
            self.x_max = np.asarray(sp["x_max"], dtype=np.float64)
            self.t_min = float(sp["T_min"])
            self.t_max = float(sp["T_max"])
            self.parameter_count = sum(p.numel() for p in net.parameters())
            self.available = True

            if clean_df is not None:
                for rname in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
                    sub = clean_df[clean_df["blade_row"] == rname]
                    if len(sub) > 0:
                        self.row_bounds[rname] = {
                            "x_m": [float(sub["x_m"].min()), float(sub["x_m"].max())],
                            "y_m": [float(sub["y_m"].min()), float(sub["y_m"].max())],
                            "z_m": [float(sub["z_m"].min()), float(sub["z_m"].max())],
                        }
        except Exception as exc:
            self.model = None
            self.load_error = f"Failed to load ThermalPINN v2 checkpoint: {exc}"

    def _require_available(self) -> None:
        if not self.available or self.model is None or self.x_min is None or self.x_max is None:
            raise RuntimeError(self.load_error or "ThermalPINN v2 checkpoint is not loaded.")

    def predict(
        self,
        x_m: float,
        y_m: float,
        z_m: float,
        time_s: float = 0.0,
        blade_row: str | None = None,
    ) -> dict[str, Any]:
        """Run CPU ThermalPINN v2 inference with exact normalization and OOD checks."""
        self._require_available()
        vals = np.array([x_m, y_m, z_m, time_s], dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("All coordinates and time must be finite numeric values.")

        valid_rows = ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2")
        if blade_row is not None and blade_row not in valid_rows:
            raise ValueError(f"Unknown blade_row '{blade_row}'. Expected one of {list(valid_rows)}.")

        c4 = vals.reshape(1, 4)
        c4_norm = 2.0 * (c4 - self.x_min) / (self.x_max - self.x_min) - 1.0
        with torch.no_grad():
            y_norm = self.model(torch.tensor(c4_norm, device=self.device, dtype=torch.float32)).cpu().numpy().ravel()[0]
        pred_k = float(y_norm * (self.t_max - self.t_min) + self.t_min)
        if not np.isfinite(pred_k):
            raise RuntimeError("ThermalPINN v2 produced a non-finite output.")

        warnings: list[str] = [
            "Experimental steady-state CFD surface StaticTemperature[K] model only; not a validated solid-blade thermal solver."
        ]
        # Global training bounds check (note: dataset only has steady-state t_s == 0.0)
        outside_spatial = bool(np.any(vals[:3] < self.x_min[:3]) or np.any(vals[:3] > self.x_max[:3]))
        outside_time = abs(float(time_s)) > 1e-12
        outside_row = False
        if blade_row is not None and blade_row in self.row_bounds:
            rb = self.row_bounds[blade_row]
            outside_row = not (
                rb["x_m"][0] <= x_m <= rb["x_m"][1]
                and rb["y_m"][0] <= y_m <= rb["y_m"][1]
                and rb["z_m"][0] <= z_m <= rb["z_m"][1]
            )

        ood = outside_spatial or outside_time or outside_row
        if outside_spatial:
            warnings.append("OOD WARNING: Spatial coordinate (x, y, z) falls outside global ThermalPINN v2 training bounds.")
        if outside_row:
            warnings.append(f"OOD WARNING: Coordinate falls outside observed {blade_row} surface bounding box.")
        if outside_time:
            warnings.append(
                f"OOD WARNING: time={time_s} s differs from training regime (steady-state sol_time=0.0 s only; no transient validation)."
            )

        per_row_val = None
        if blade_row is not None and self.metrics_summary:
            per_row_val = self.metrics_summary.get("per_blade_row", {}).get(blade_row)

        return {
            "model_name": "ThermalPINN",
            "model_version": "v2",
            "blade_row": blade_row,
            "coordinates_m": {"x_m": float(x_m), "y_m": float(y_m), "z_m": float(z_m)},
            "time_s": float(time_s),
            "predicted_temperature_K": pred_k,
            "units": {"coordinates": "m", "time": "s", "temperature": "K"},
            "prediction_status": "experimental_ood" if ood else "experimental_in_bounds",
            "ood_warning": ood,
            "warnings": warnings,
            "validation_info": {
                "overall_test_mae_K": self.metrics_summary.get("test_mae_K") if self.metrics_summary else None,
                "overall_test_rmse_K": self.metrics_summary.get("test_rmse_K") if self.metrics_summary else None,
                "overall_test_r2_note": "Global R2=0.9808 reflects 99.874% inter-stage variance; all per-row R2 values are negative (-2.91 to -30.71).",
                "row_mean_baseline_mae_K": 4.3048,
                "per_blade_row_metrics": per_row_val,
            },
            "scientific_scope": "Experimental steady-state CFD surface StaticTemperature[K] surrogate (not validated solid-blade temperature, transient heating, or stress).",
        }

    def predict_batch_surface(self, assembly: dict[str, Any]) -> dict[str, Any]:
        """Compute ThermalPINN v2 predictions, |Pred - Actual|, and OOD flags on exact assembly vertices."""
        self._require_available()
        if self.surface_cache is not None:
            return self.surface_cache

        x_origin_mm = float(assembly["x_origin_mm"])
        rows_out: dict[str, Any] = {}
        global_max_err = 0.0
        global_pred_min = float("inf")
        global_pred_max = float("-inf")

        for rname, rdata in assembly["rows"].items():
            pos = np.asarray(rdata["positions_mm"], dtype=np.float64).reshape(-1, 3)
            actual_t = np.asarray(rdata["temps_K"], dtype=np.float64)
            xyz_m = np.empty_like(pos)
            xyz_m[:, 0] = (pos[:, 0] + x_origin_mm) * 1e-3
            xyz_m[:, 1] = pos[:, 1] * 1e-3
            xyz_m[:, 2] = pos[:, 2] * 1e-3
            t_col = np.zeros((len(xyz_m), 1), dtype=np.float64)
            c4 = np.hstack([xyz_m, t_col])
            c4_norm = 2.0 * (c4 - self.x_min) / (self.x_max - self.x_min) - 1.0

            with torch.no_grad():
                y_norm = self.model(torch.tensor(c4_norm, device=self.device, dtype=torch.float32)).cpu().numpy().ravel()
            pred_t = y_norm * (self.t_max - self.t_min) + self.t_min
            abs_err = np.abs(pred_t - actual_t)
            signed_err = pred_t - actual_t
            ood_mask = np.any((xyz_m < self.x_min[:3]) | (xyz_m > self.x_max[:3]), axis=1)

            global_max_err = max(global_max_err, float(abs_err.max()))
            global_pred_min = min(global_pred_min, float(pred_t.min()))
            global_pred_max = max(global_pred_max, float(pred_t.max()))

            rows_out[rname] = {
                "pinn_temps_K": [round(float(v), 2) for v in pred_t],
                "abs_error_K": [round(float(v), 2) for v in abs_err],
                "signed_error_K": [round(float(v), 2) for v in signed_err],
                "ood_flags": [bool(f) for f in ood_mask],
                "ood_count": int(ood_mask.sum()),
                "mae_K": round(float(abs_err.mean()), 3),
                "rmse_K": round(float(np.sqrt(np.mean(signed_err**2))), 3),
                "max_abs_error_K": round(float(abs_err.max()), 3),
                "pred_range_K": [round(float(pred_t.min()), 2), round(float(pred_t.max()), 2)],
            }

        self.surface_cache = {
            "model_name": "ThermalPINN",
            "model_version": "v2",
            "note": (
                "Full-surface visualization includes training AND held-out nodes (do NOT interpret surface MAE as test accuracy). "
                "Held-out Milestone 3 test metrics: Overall MAE=14.576 K, RMSE=20.049 K, global R2=0.9808, "
                "per-row R2=-2.91 to -30.71 (row-mean baseline MAE=4.305 K)."
            ),
            "global_pred_range_K": [round(global_pred_min, 2), round(global_pred_max, 2)],
            "global_max_abs_error_K": round(global_max_err, 2),
            "rows": rows_out,
        }
        return self.surface_cache

    def get_status(self, phase9_registry_loaded: bool = False, phase9_entry_count: int = 0) -> dict[str, Any]:
        """Return transparent availability vs. scientific validation status."""
        return {
            "pinn_v2": {
                "available": self.available,
                "load_error": self.load_error,
                "checkpoint_path": str(self.checkpoint_path),
                "model_class": "ThermalPINN",
                "model_version": "v2",
                "architecture": self.model_config,
                "activation": "Tanh",
                "parameter_count": self.parameter_count,
                "device": str(self.device),
                "units": {"inputs": ["x_m", "y_m", "z_m", "t_s"], "output": "StaticTemperature[K]"},
                "training_bounds": {
                    "x_min": self.x_min.tolist() if self.x_min is not None else None,
                    "x_max": self.x_max.tolist() if self.x_max is not None else None,
                    "T_min_K": self.t_min if self.available else None,
                    "T_max_K": self.t_max if self.available else None,
                    "steady_state_only": True,
                },
                "validation_status": "experimental_poor_local_accuracy",
                "validation_summary": {
                    "test_mae_K": self.metrics_summary.get("test_mae_K") if self.metrics_summary else None,
                    "test_rmse_K": self.metrics_summary.get("test_rmse_K") if self.metrics_summary else None,
                    "global_r2": self.metrics_summary.get("test_r2") if self.metrics_summary else None,
                    "row_mean_baseline_mae_K": 4.3048,
                    "per_row_r2_all_negative": True,
                    "per_blade_row": self.metrics_summary.get("per_blade_row") if self.metrics_summary else None,
                },
                "limitations": [
                    "Steady-state adiabatic gas-phase CFD surface StaticTemperature[K] only (sol_time=0.0, WallTemperature=0.0).",
                    "Does NOT predict solid-blade internal temperature, transient heating, or thermal stress.",
                    "Global R2=0.9808 reflects 99.874% inter-stage variance; all per-row R2 values are negative (-2.91 to -30.71).",
                    "A constant row-mean baseline (MAE=4.305 K) outperforms ThermalPINN v2 (MAE=14.576 K).",
                    "Nearest-neighbor or bbox checks are geometric coverage warnings, not calibrated uncertainty.",
                ],
            },
            "phase9_registry": {
                "loaded_from_file": phase9_registry_loaded,
                "entry_count": phase9_entry_count,
            },
        }
