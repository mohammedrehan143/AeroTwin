"""Phase 9 task-aware inference service and model registry loader."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from sklearn.neighbors import KNeighborsRegressor

from app.core.config import Settings
from app.services.analytics import ThermalAnalyticsEngine
from app.services.cfd_loader import (
    ROW_ORDER,
    build_buffered_axial_extrap_split,
    build_buffered_spatial_block_split,
    load_clean_surface_df,
    load_turbine_assembly_with_fallback,
)

FROZEN_SELECTION = {
    "interpolation": {
        "Rotor_1": {"model_type": "knn", "k": 10},
        "Rotor_2": {"model_type": "knn", "k": 5},
        "Stator_1": {"model_type": "knn", "k": 5},
        "Stator_2": {"model_type": "knn", "k": 10},
    },
    "extrapolation": {
        "Rotor_1": {"model_type": "mlp", "ckpt_rel": "phase5_per_row/p7_bmB_extrap_Rotor_1_mlp.pt"},
        "Rotor_2": {"model_type": "knn", "k": 10},
        "Stator_1": {"model_type": "knn", "k": 10},
        "Stator_2": {"model_type": "knn", "k": 5},
    },
}


class RowScaler3D:
    """Exact Phase 5/9 per-row 3D input and target scaler."""

    def fit(self, xyz: np.ndarray, t_k: np.ndarray) -> "RowScaler3D":
        self.x_min = xyz.min(axis=0)
        self.x_max = xyz.max(axis=0)
        span = np.where((self.x_max - self.x_min) < 1e-12, 1.0, self.x_max - self.x_min)
        self.x_max = self.x_min + span
        self.t_mean = float(t_k.mean())
        self.t_std = float(t_k.std()) if float(t_k.std()) > 1e-12 else 1.0
        return self

    def transform_x(self, xyz: np.ndarray) -> np.ndarray:
        return 2.0 * (xyz - self.x_min) / (self.x_max - self.x_min) - 1.0

    def inverse_y(self, y_norm: np.ndarray) -> np.ndarray:
        return y_norm * self.t_std + self.t_mean


class AeroTwinInferenceService:
    """Manages Phase 9 registry, models, 3D surface geometry, and prediction history."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.registry: list[dict[str, Any]] = []
        self.registry_from_file: bool = False
        self.artifacts: dict[str, dict[str, dict[str, Any]]] = {"interpolation": {}, "extrapolation": {}}
        self.clean_df = None
        self.analytics_engine: ThermalAnalyticsEngine | None = None
        self.assembly_cache: dict[str, Any] | None = None
        self.assembly_source: str | None = None
        self.history: list[dict[str, Any]] = []
        self.mlp_load_error: str | None = None

    def initialize(self) -> None:
        self.clean_df = load_clean_surface_df(
            self.settings.processed_csv_path, self.settings.data_archive_path
        )
        self.analytics_engine = ThermalAnalyticsEngine(self.clean_df)
        bmA_tr, _, _ = build_buffered_spatial_block_split(self.clean_df, block_idx_test=4, block_idx_val=1)
        bmB_tr, _, _ = build_buffered_axial_extrap_split(self.clean_df)
        task_train = {"interpolation": bmA_tr, "extrapolation": bmB_tr}

        if self.settings.registry_path.exists():
            self.registry = json.loads(self.settings.registry_path.read_text(encoding="utf-8"))
            self.registry_from_file = True

        for task_name, row_cfgs in FROZEN_SELECTION.items():
            tr_df = task_train[task_name]
            for rname, cfg in row_cfgs.items():
                tr_r = tr_df[tr_df["blade_row"] == rname]
                X_tr_xyz = tr_r[["x_m", "y_m", "z_m"]].values
                y_tr_k = tr_r["T_K"].values
                tree = cKDTree(X_tr_xyz * 1e3)
                d_self, _ = tree.query(X_tr_xyz * 1e3, k=2)
                p95_spacing = float(np.percentile(d_self[:, 1], 95))

                entry: dict[str, Any] = {
                    "cfg": cfg,
                    "tree_mm": tree,
                    "xyz_min_m": X_tr_xyz.min(axis=0),
                    "xyz_max_m": X_tr_xyz.max(axis=0),
                    "p95_train_spacing_mm": p95_spacing,
                    "available": True,
                    "unavailable_reason": None,
                }
                if cfg["model_type"] == "knn":
                    entry["predictor"] = KNeighborsRegressor(n_neighbors=cfg["k"]).fit(X_tr_xyz, y_tr_k)
                else:
                    ckpt_path = self.settings.checkpoint_dir / cfg["ckpt_rel"]
                    if not ckpt_path.exists():
                        entry["available"] = False
                        entry["unavailable_reason"] = f"Missing checkpoint: {ckpt_path}"
                    else:
                        try:
                            import torch
                            import torch.nn as nn

                            class SurfaceMLP3D(nn.Module):
                                def __init__(self, in_dim: int = 3, hidden_dim: int = 64, num_layers: int = 4):
                                    super().__init__()
                                    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
                                    for _ in range(num_layers - 1):
                                        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
                                    layers.append(nn.Linear(hidden_dim, 1))
                                    self.net = nn.Sequential(*layers)

                                def forward(self, x: torch.Tensor) -> torch.Tensor:
                                    return self.net(x)

                            sc = RowScaler3D().fit(X_tr_xyz, y_tr_k)
                            net = SurfaceMLP3D()
                            ckpt = torch.load(str(ckpt_path), map_location="cpu")
                            net.load_state_dict(ckpt["state_dict"])
                            net.eval()
                            entry["predictor"] = net
                            entry["scaler"] = sc
                        except Exception as exc:  # pragma: no cover
                            entry["available"] = False
                            entry["unavailable_reason"] = f"PyTorch load error: {exc}"
                            self.mlp_load_error = str(exc)

                self.artifacts[task_name][rname] = entry

    def predict(self, coordinates: np.ndarray, blade_row: str, task: str) -> dict[str, Any]:
        if task not in FROZEN_SELECTION:
            raise ValueError(f"Unknown task '{task}'. Expected 'interpolation' or 'extrapolation'.")
        if blade_row not in ROW_ORDER:
            raise ValueError(f"Unknown blade_row '{blade_row}'. Expected one of {ROW_ORDER}.")

        coords = np.asarray(coordinates, dtype=np.float64)
        if coords.ndim == 1:
            coords = coords.reshape(1, -1)
        if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
            raise ValueError("coordinates must be finite with shape (3,) or (N, 3) in physical metres.")

        art = self.artifacts[task][blade_row]
        if not art["available"]:
            raise RuntimeError(art["unavailable_reason"] or "Model checkpoint unavailable.")

        if art["cfg"]["model_type"] == "knn":
            preds_k = art["predictor"].predict(coords)
            model_name = f"{art['cfg']['k']}-NN"
        else:
            import torch

            net = art["predictor"]
            with torch.no_grad():
                x_t = torch.tensor(art["scaler"].transform_x(coords), dtype=torch.float32)
                preds_k = art["scaler"].inverse_y(net(x_t).numpy().ravel())
            model_name = "Independent_MLP"

        nn_dist_mm, _ = art["tree_mm"].query(coords * 1e3, k=1)
        outside_bbox = np.any((coords < art["xyz_min_m"]) | (coords > art["xyz_max_m"]), axis=1)
        dist_thresh_mm = max(5.0 * art["p95_train_spacing_mm"], 10.0)
        extreme_thresh_mm = max(10.0 * art["p95_train_spacing_mm"], 20.0)
        excessive_dist = nn_dist_mm > dist_thresh_mm
        extreme_dist = nn_dist_mm > extreme_thresh_mm
        ood_flags = outside_bbox | excessive_dist

        severities: list[str] = []
        for idx in range(len(coords)):
            if extreme_dist[idx] or (task == "interpolation" and outside_bbox[idx] and excessive_dist[idx]):
                severities.append("extreme_ood")
            elif outside_bbox[idx] or excessive_dist[idx]:
                severities.append("expected_extrapolation")
            else:
                severities.append("in_domain")

        if "extreme_ood" in severities:
            overall_severity = "extreme_ood"
        elif "expected_extrapolation" in severities:
            overall_severity = "expected_extrapolation"
        else:
            overall_severity = "in_domain"

        warnings_list: list[str] = []
        if outside_bbox.any():
            prefix = "Axial/domain extrapolation warning" if task == "extrapolation" else "Out-of-bbox interpolation warning"
            warnings_list.append(
                f"{prefix}: {int(outside_bbox.sum())}/{len(coords)} point(s) outside training bbox."
            )
        if excessive_dist.any():
            warnings_list.append(
                f"Excessive NN distance warning: max NN dist = {nn_dist_mm.max():.2f} mm (train P95 spacing = {art['p95_train_spacing_mm']:.2f} mm)."
            )
        if overall_severity == "extreme_ood":
            warnings_list.append(
                f"EXTREME OOD warning: query exceeds {extreme_thresh_mm:.1f} mm distance bound or supported {task} domain; prediction is unreliable."
            )

        reg_metrics = None
        for entry in self.registry:
            if entry.get("blade_row") == blade_row and entry.get("task") == task:
                reg_metrics = entry.get("validation_metrics")
                break

        result = {
            "blade_row": blade_row,
            "task": task,
            "selected_model": model_name,
            "model_status": "primary_validated",
            "units": {"coordinates": "m", "temperature": "K"},
            "predictions_K": [float(v) for v in preds_k],
            "nn_dist_mm": [float(v) for v in nn_dist_mm],
            "train_p95_spacing_mm": art["p95_train_spacing_mm"],
            "within_training_bbox": [bool(~f) for f in outside_bbox],
            "ood_warning": bool(ood_flags.any()),
            "ood_severity": overall_severity,
            "ood_severity_per_point": severities,
            "warnings": warnings_list,
            "validation_metrics": reg_metrics,
            "scientific_scope": "Experimental steady-state CFD surface StaticTemperature[K] surrogate (not validated solid-blade temperature).",
        }
        self.history.insert(
            0,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "blade_row": blade_row,
                "task": task,
                "selected_model": model_name,
                "count": len(coords),
                "mean_pred_K": float(np.mean(preds_k)),
                "max_nn_dist_mm": float(np.max(nn_dist_mm)),
                "ood_warning": bool(ood_flags.any()),
                "ood_severity": overall_severity,
            },
        )
        self.history = self.history[:100]
        return result

    def get_geometry(self, stride: int = 2) -> dict[str, Any]:
        """Return actual CFD airfoil surface coordinates and StaticTemperature[K] per blade row."""
        rows_out = {}
        for rname in ROW_ORDER:
            sub = self.clean_df[self.clean_df["blade_row"] == rname].iloc[::max(stride, 1)]
            rows_out[rname] = {
                "count": int(len(sub)),
                "x_m": sub["x_m"].round(6).tolist(),
                "y_m": sub["y_m"].round(6).tolist(),
                "z_m": sub["z_m"].round(6).tolist(),
                "T_K": sub["T_K"].round(3).tolist(),
            }
        return {
            "source": "EEE-HPT-2_Stage.zip (Airfoil SurfData, steady-state CFD StaticTemperature[K])",
            "units": {"coordinates": "m", "temperature": "K"},
            "rows": rows_out,
        }

    def get_assembly(self) -> dict[str, Any]:
        """Return full 360-degree NASA EEE 2-Stage HPT assembly metadata & source blade meshes."""
        if self.assembly_cache is None:
            payload = load_turbine_assembly_with_fallback(
                self.settings.data_archive_path, self.settings.assembly_cache_path
            )
            self.assembly_source = payload.get("assembly_source")
            self.assembly_cache = payload
        return self.assembly_cache
