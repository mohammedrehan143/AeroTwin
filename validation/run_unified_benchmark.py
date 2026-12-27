"""AeroTwin Week 4: Unified, Leakage-Free Scientific Validation Benchmark.

Strictly read-only with respect to datasets, existing checkpoints, notebooks,
backend, frontend, and previously saved results. Writes outputs ONLY to:
  - results/validation/unified_benchmark_summary.json
  - results/validation/unified_benchmark_summary.csv
  - results/validation/unified_benchmark_predictions.csv
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from sklearn.neighbors import KNeighborsRegressor

# ---------------------------------------------------------------------------
# Paths (strictly relative to repo root)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = REPO_ROOT / "data" / "processed" / "eee_hpt_airfoil_surface_clean.csv"
PINN_V2_CKPT = REPO_ROOT / "checkpoints" / "aerotwin_pinn_v2_checkpoint.pt"
PINN_V2_WEIGHTS = REPO_ROOT / "models" / "pinn" / "aerotwin_pinn_v2_weights.pt"
PINN_V2_META = REPO_ROOT / "models" / "pinn" / "aerotwin_pinn_v2_metadata.json"
PHASE5_CKPT_DIR = REPO_ROOT / "checkpoints" / "phase5_per_row"
PHASE9_REGISTRY = REPO_ROOT / "checkpoints" / "phase9" / "aerotwin_model_registry_phase9.json"
OUT_DIR = REPO_ROOT / "results" / "validation"

ROW_ORDER = ["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]

FROZEN_SELECTION = {
    "interpolation": {
        "Stator_1": {"model_type": "knn", "k": 5},
        "Rotor_1": {"model_type": "knn", "k": 10},
        "Stator_2": {"model_type": "knn", "k": 10},
        "Rotor_2": {"model_type": "knn", "k": 5},
    },
    "extrapolation": {
        "Stator_1": {"model_type": "knn", "k": 10},
        "Rotor_1": {"model_type": "mlp", "ckpt_name": "p7_bmB_extrap_Rotor_1_mlp.pt"},
        "Stator_2": {"model_type": "knn", "k": 5},
        "Rotor_2": {"model_type": "knn", "k": 10},
    },
}


# ---------------------------------------------------------------------------
# Model & Scaler definitions (exact match to notebook / backend)
# ---------------------------------------------------------------------------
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


class SurfaceMLP3D(nn.Module):
    """Exact notebook Phase 5/7 SurfaceMLP3D architecture (3 -> 64x4 SiLU -> 1, 12,801 params)."""

    def __init__(self, in_dim: int = 3, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RowScaler3D:
    """Exact Phase 5/7/9 per-row 3D input and target scaler."""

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

    def transform_y(self, t_k: np.ndarray) -> np.ndarray:
        return (t_k - self.t_mean) / self.t_std

    def inverse_y(self, y_norm: np.ndarray) -> np.ndarray:
        return y_norm * self.t_std + self.t_mean


# ---------------------------------------------------------------------------
# Exact spatial split builders (copied verbatim from cfd_loader.py / notebook)
# ---------------------------------------------------------------------------
def build_buffered_spatial_block_split(
    df_all: pd.DataFrame,
    block_idx_test: int = 4,
    block_idx_val: int = 1,
    n_z_blocks: int = 10,
    buffer_mm: float = 4.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr_parts, va_parts, te_parts = [], [], []
    for rname in ROW_ORDER:
        sub = df_all[df_all["blade_row"] == rname].copy().reset_index(drop=True)
        z_bins = pd.qcut(sub["z_m"], q=n_z_blocks, labels=False, duplicates="drop")
        te_mask = (z_bins == block_idx_test).values
        va_mask_raw = (z_bins == block_idx_val).values
        xyz_mm = sub[["x_m", "y_m", "z_m"]].values * 1e3
        d_to_te, _ = cKDTree(xyz_mm[te_mask]).query(xyz_mm, k=1)
        va_mask = va_mask_raw & (d_to_te >= buffer_mm)
        d_to_va, _ = cKDTree(xyz_mm[va_mask]).query(xyz_mm, k=1)
        tr_mask = (~te_mask) & (~va_mask_raw) & (d_to_te >= buffer_mm) & (d_to_va >= buffer_mm)
        tr_parts.append(sub[tr_mask])
        va_parts.append(sub[va_mask])
        te_parts.append(sub[te_mask])
    return (
        pd.concat(tr_parts, ignore_index=True),
        pd.concat(va_parts, ignore_index=True),
        pd.concat(te_parts, ignore_index=True),
    )


def build_buffered_axial_extrap_split(
    df_all: pd.DataFrame, buffer_mm: float = 3.5
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr_parts, va_parts, te_parts = [], [], []
    for rname in ROW_ORDER:
        sub = df_all[df_all["blade_row"] == rname].copy().reset_index(drop=True)
        x_q60 = sub["x_m"].quantile(0.60)
        te_mask = (sub["x_m"] >= sub["x_m"].quantile(0.82)).values
        xyz_mm = sub[["x_m", "y_m", "z_m"]].values * 1e3
        d_to_te, _ = cKDTree(xyz_mm[te_mask]).query(xyz_mm, k=1)
        va_mask = (sub["x_m"].values > x_q60) & (~te_mask) & (d_to_te >= buffer_mm)
        d_to_va, _ = cKDTree(xyz_mm[va_mask]).query(xyz_mm, k=1)
        tr_mask = (sub["x_m"].values <= x_q60) & (d_to_va >= buffer_mm) & (d_to_te >= buffer_mm)
        tr_parts.append(sub[tr_mask])
        va_parts.append(sub[va_mask])
        te_parts.append(sub[te_mask])
    return (
        pd.concat(tr_parts, ignore_index=True),
        pd.concat(va_parts, ignore_index=True),
        pd.concat(te_parts, ignore_index=True),
    )


def build_pinn_v2_split(df_all: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    z_q40 = df_all.groupby("blade_row_id")["z_m"].transform(lambda s: s.quantile(0.40))
    z_q60 = df_all.groupby("blade_row_id")["z_m"].transform(lambda s: s.quantile(0.60))
    is_holdout = (df_all["z_m"] >= z_q40) & (df_all["z_m"] <= z_q60)
    return (
        df_all[~is_holdout].reset_index(drop=True),
        df_all[is_holdout].reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_row_uid(df: pd.DataFrame) -> pd.Series:
    return (
        df["blade_row_id"].astype(str)
        + "_"
        + df["X"].round(6).astype(str)
        + "_"
        + df["Y"].round(6).astype(str)
        + "_"
        + df["Z"].round(6).astype(str)
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    assert y_true.shape == y_pred.shape and len(y_true) > 0
    assert np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred)), "Non-finite metric inputs!"

    err = y_pred - y_true  # signed bias convention: Pred - Actual
    abs_err = np.abs(err)
    mse = float(np.mean(err ** 2))
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    sse = float(np.sum(err ** 2))
    r2 = float(1.0 - sse / sst) if sst > 0 else float("nan")
    bias = float(np.mean(err))
    var_err = float(np.mean((err - bias) ** 2))
    var_true = float(np.var(y_true))
    std_true = float(np.std(y_true))
    std_pred = float(np.std(y_pred))
    pearson_r = (
        float(np.corrcoef(y_true, y_pred)[0, 1])
        if std_true > 1e-12 and std_pred > 1e-12
        else float("nan")
    )
    return {
        "n": int(len(y_true)),
        "mae_K": float(np.mean(abs_err)),
        "rmse_K": float(np.sqrt(mse)),
        "r2": r2,
        "mean_bias_K": bias,
        "p95_abs_err_K": float(np.percentile(abs_err, 95)),
        "max_abs_err_K": float(np.max(abs_err)),
        "pearson_r": pearson_r,
        "target_mean_K": float(np.mean(y_true)),
        "target_std_K": std_true,
        "pred_mean_K": float(np.mean(y_pred)),
        "pred_std_K": std_pred,
        "mse_K2": mse,
        "bias_sq_K2": float(bias ** 2),
        "err_var_K2": var_err,
        "target_var_K2": var_true,
        "std_ratio_pred_over_true": float(std_pred / std_true) if std_true > 1e-12 else float("nan"),
    }


def distance_stats_mm(train_xyz_m: np.ndarray, test_xyz_m: np.ndarray) -> dict[str, float]:
    dists_mm, _ = cKDTree(train_xyz_m * 1e3).query(test_xyz_m * 1e3, k=1)
    return {
        "min_mm": float(np.min(dists_mm)),
        "median_mm": float(np.median(dists_mm)),
        "p95_mm": float(np.percentile(dists_mm, 95)),
        "max_mm": float(np.max(dists_mm)),
    }


def load_pinn_v2(device: torch.device) -> tuple[ThermalPINN, dict[str, Any], dict[str, Any]]:
    ckpt = torch.load(str(PINN_V2_CKPT), map_location=device)
    weights = torch.load(str(PINN_V2_WEIGHTS), map_location=device)
    meta = json.loads(PINN_V2_META.read_text(encoding="utf-8"))

    # Strict equality between checkpoint state_dict and exported weights.pt
    max_w_diff = max(float((ckpt["model_state_dict"][k] - weights[k]).abs().max()) for k in weights)
    assert max_w_diff == 0.0, f"PINN v2 checkpoint/weights mismatch: {max_w_diff}"
    assert ckpt["scaler_params"] == meta["scaler_params"], "PINN v2 scaler_params != metadata.json"

    net = ThermalPINN(**ckpt["model_config"]).to(device, dtype=torch.float32)
    net.load_state_dict(ckpt["model_state_dict"], strict=True)
    net.eval()
    return net, ckpt["scaler_params"], ckpt["model_config"]


def predict_pinn_v2(
    net: ThermalPINN, sp: dict[str, Any], df_eval: pd.DataFrame, device: torch.device
) -> np.ndarray:
    x_min = np.asarray(sp["x_min"], dtype=np.float64)
    x_max = np.asarray(sp["x_max"], dtype=np.float64)
    t_min = float(sp["T_min"])
    t_max = float(sp["T_max"])
    coords = df_eval[["x_m", "y_m", "z_m", "t_s"]].values.astype(np.float64)
    coords_norm = 2.0 * (coords - x_min) / (x_max - x_min) - 1.0
    with torch.no_grad():
        y_norm = net(torch.tensor(coords_norm, device=device, dtype=torch.float32)).cpu().numpy().ravel()
    preds = y_norm * (t_max - t_min) + t_min
    assert np.all(np.isfinite(preds)), "ThermalPINN v2 returned non-finite predictions"
    return preds.astype(np.float64)


def load_and_verify_surface_mlp(
    ckpt_path: Path,
    tr_r: pd.DataFrame,
    va_r: pd.DataFrame,
    tol: float = 1e-5,
) -> tuple[bool, SurfaceMLP3D | None, RowScaler3D | None, dict[str, Any]]:
    """Strictly verify SurfaceMLP3D architecture, scaler, and split via best_val_loss."""
    info: dict[str, Any] = {"checkpoint": str(ckpt_path.relative_to(REPO_ROOT))}
    if not ckpt_path.exists():
        info["verified"] = False
        info["reason"] = "Checkpoint file missing"
        return False, None, None, info
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu")
        if "state_dict" not in ckpt:
            raise ValueError("Missing 'state_dict' key")
        sc = RowScaler3D().fit(tr_r[["x_m", "y_m", "z_m"]].values, tr_r["T_K"].values)
        net = SurfaceMLP3D(in_dim=3, hidden_dim=64, num_layers=4)
        net.load_state_dict(ckpt["state_dict"], strict=True)
        net.eval()

        # Verify against stored best_val_loss on exact scaled validation split
        with torch.no_grad():
            x_va = torch.tensor(sc.transform_x(va_r[["x_m", "y_m", "z_m"]].values), dtype=torch.float32)
            y_va_true = sc.transform_y(va_r["T_K"].values)
            y_va_pred = net(x_va).numpy().ravel()
        recomputed_val_mse = float(np.mean((y_va_pred - y_va_true) ** 2))
        stored_val_mse = float(ckpt["best_val_loss"])
        abs_diff = abs(recomputed_val_mse - stored_val_mse)

        info.update({
            "sha256": sha256_file(ckpt_path),
            "parameter_count": int(sum(p.numel() for p in net.parameters())),
            "best_epoch": int(ckpt["best_epoch"]),
            "stored_best_val_loss": stored_val_mse,
            "recomputed_val_loss": recomputed_val_mse,
            "val_loss_abs_diff": abs_diff,
            "verified": bool(abs_diff <= tol),
        })
        if abs_diff > tol:
            info["reason"] = f"val_loss mismatch {abs_diff:.3e} > tol {tol:.1e}"
            return False, None, None, info
        return True, net, sc, info
    except Exception as exc:
        info["verified"] = False
        info["reason"] = str(exc)
        return False, None, None, info


def variance_decomposition(y_true: np.ndarray, row_labels: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    grand_mean = float(y_true.mean())
    sst_total = float(np.sum((y_true - grand_mean) ** 2))
    sst_between = 0.0
    sst_within = 0.0
    for r in ROW_ORDER:
        m = row_labels == r
        if np.any(m):
            yr = y_true[m]
            rm = float(yr.mean())
            sst_between += float(len(yr) * (rm - grand_mean) ** 2)
            sst_within += float(np.sum((yr - rm) ** 2))
    sse_total = float(np.sum((y_pred - y_true) ** 2))
    return {
        "n_total": int(len(y_true)),
        "sst_total_K2": sst_total,
        "sst_between_rows_K2": sst_between,
        "sst_within_rows_K2": sst_within,
        "between_rows_pct": float(100.0 * sst_between / sst_total) if sst_total > 0 else float("nan"),
        "within_rows_pct": float(100.0 * sst_within / sst_total) if sst_total > 0 else float("nan"),
        "sse_total_K2": sse_total,
        "global_r2": float(1.0 - sse_total / sst_total) if sst_total > 0 else float("nan"),
        "pooled_within_row_r2": float(1.0 - sse_total / sst_within) if sst_within > 0 else float("nan"),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    # ------------------------------------------------------------------
    # 1. Dataset & Environment Fingerprints
    # ------------------------------------------------------------------
    assert DATA_CSV.exists(), f"Missing dataset: {DATA_CSV}"
    df = pd.read_csv(DATA_CSV)
    df["row_uid"] = make_row_uid(df)
    assert df["row_uid"].nunique() == len(df), "Duplicate (blade_row_id, X, Y, Z) rows found!"

    fingerprint_paths = [
        DATA_CSV,
        PINN_V2_CKPT,
        PINN_V2_WEIGHTS,
        PINN_V2_META,
        PHASE9_REGISTRY,
        PHASE5_CKPT_DIR / "p7_bmB_extrap_Rotor_1_mlp.pt",
        *[PHASE5_CKPT_DIR / f"p7_bmA_interp_{r}_mlp.pt" for r in ROW_ORDER],
    ]
    file_hashes = {
        str(p.relative_to(REPO_ROOT)): sha256_file(p)
        for p in fingerprint_paths
        if p.exists()
    }

    env_info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "device": str(device),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "dataset_rows": int(len(df)),
        "dataset_rows_per_blade": {r: int((df["blade_row"] == r).sum()) for r in ROW_ORDER},
        "file_sha256": file_hashes,
    }

    # ------------------------------------------------------------------
    # 2. Load & Verify ThermalPINN v2
    # ------------------------------------------------------------------
    pinn_net, pinn_sp, pinn_cfg = load_pinn_v2(device)
    pinn_tr_df, pinn_ho_df = build_pinn_v2_split(df)
    pinn_tr_uids = set(pinn_tr_df["row_uid"])
    pinn_ho_uids = set(pinn_ho_df["row_uid"])
    assert len(pinn_tr_uids & pinn_ho_uids) == 0, "PINN v2 train/holdout overlap!"

    # Verify PINN v2 scaler matches reconstructed train set to machine epsilon
    rec_x_min = pinn_tr_df[["x_m", "y_m", "z_m", "t_s"]].values.min(axis=0)
    rec_x_max = pinn_tr_df[["x_m", "y_m", "z_m", "t_s"]].values.max(axis=0)
    span = rec_x_max - rec_x_min
    span[span < 1e-12] = 1.0
    rec_x_max = rec_x_min + span
    max_xmin_diff = float(np.max(np.abs(rec_x_min - np.asarray(pinn_sp["x_min"], dtype=np.float64))))
    max_xmax_diff = float(np.max(np.abs(rec_x_max - np.asarray(pinn_sp["x_max"], dtype=np.float64))))
    assert max_xmin_diff < 1e-12 and max_xmax_diff < 1e-12, "PINN v2 scaler mismatch vs train_df!"

    # ------------------------------------------------------------------
    # 3. Build Exact Benchmark A (Interp) & Benchmark B (Extrap) Splits
    # ------------------------------------------------------------------
    bmA_tr, bmA_va, bmA_te = build_buffered_spatial_block_split(df, block_idx_test=4, block_idx_val=1, n_z_blocks=10, buffer_mm=4.0)
    bmB_tr, bmB_va, bmB_te = build_buffered_axial_extrap_split(df, buffer_mm=3.5)

    # Hard zero-overlap integrity assertions
    integrity_checks: dict[str, Any] = {}
    for label, tr, va, te, min_buf in [
        ("benchmark_A_interpolation", bmA_tr, bmA_va, bmA_te, 4.0),
        ("benchmark_B_extrapolation", bmB_tr, bmB_va, bmB_te, 3.5),
    ]:
        s_tr, s_va, s_te = set(tr["row_uid"]), set(va["row_uid"]), set(te["row_uid"])
        assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0, f"{label} overlap!"
        in_pinn_tr = len(s_te & pinn_tr_uids)
        in_pinn_ho = len(s_te & pinn_ho_uids)
        per_row_dists = {}
        for r in ROW_ORDER:
            tr_r = tr[tr["blade_row"] == r][["x_m", "y_m", "z_m"]].values
            va_r = va[va["blade_row"] == r][["x_m", "y_m", "z_m"]].values
            te_r = te[te["blade_row"] == r][["x_m", "y_m", "z_m"]].values
            d_tr_te = distance_stats_mm(tr_r, te_r)
            d_va_te = distance_stats_mm(va_r, te_r)
            assert d_tr_te["min_mm"] >= min_buf - 1e-6, f"{label} {r} train->test min dist {d_tr_te['min_mm']} < {min_buf}"
            assert d_va_te["min_mm"] >= min_buf - 1e-6, f"{label} {r} val->test min dist {d_va_te['min_mm']} < {min_buf}"
            d_pinn_tr_te = distance_stats_mm(
                pinn_tr_df[pinn_tr_df["blade_row"] == r][["x_m", "y_m", "z_m"]].values, te_r
            )
            per_row_dists[r] = {
                "n_train": int(len(tr_r)),
                "n_val": int(len(va_r)),
                "n_test": int(len(te_r)),
                "phase9_train_to_test_mm": d_tr_te,
                "phase9_val_to_test_mm": d_va_te,
                "pinn_v2_train_to_test_mm": d_pinn_tr_te,
            }
        integrity_checks[label] = {
            "buffer_mm_required": min_buf,
            "zero_split_overlap_verified": True,
            "test_in_pinn_v2_train": int(in_pinn_tr),
            "test_in_pinn_v2_holdout": int(in_pinn_ho),
            "pinn_v2_leakage_free_on_test": bool(in_pinn_tr == 0),
            "per_row": per_row_dists,
        }

    assert integrity_checks["benchmark_A_interpolation"]["test_in_pinn_v2_train"] == 0, (
        "Benchmark A unexpectedly overlaps PINN v2 training set!"
    )

    # ------------------------------------------------------------------
    # 4. Evaluate All Tracks & Collect Aligned Predictions
    # ------------------------------------------------------------------
    summary_rows: list[dict[str, Any]] = []
    pred_records: list[pd.DataFrame] = []
    mlp_verification: dict[str, Any] = {"benchmark_A_interpolation": {}, "benchmark_B_extrapolation": {}}
    var_decomps: dict[str, Any] = {}

    def record(track: str, blade_row: str, model_label: str, df_eval: pd.DataFrame, preds: np.ndarray, extra: dict[str, Any] | None = None):
        y_true = df_eval["T_K"].values.astype(np.float64)
        m = compute_metrics(y_true, preds)
        row_out = {"track": track, "blade_row": blade_row, "model": model_label, **m}
        if extra:
            row_out.update(extra)
        summary_rows.append(row_out)

        tmp = df_eval[["blade_row_id", "blade_row", "x_m", "y_m", "z_m", "T_K"]].copy().reset_index(drop=True)
        tmp.insert(0, "track", track)
        tmp.insert(1, "model", model_label)
        tmp["pred_K"] = preds
        tmp["error_K"] = preds - y_true
        tmp["abs_error_K"] = np.abs(preds - y_true)
        pred_records.append(tmp)

    # --- TRACK 1: Spatial Interpolation (Benchmark A, N=2,100, 525/row) ---
    t1_coords_ref: dict[str, np.ndarray] = {}
    t1_all_true, t1_all_row = [], []
    t1_preds_by_model: dict[str, list[np.ndarray]] = {
        "ThermalPINN_v2": [],
        "Phase9_KNN": [],
        "Phase7_PerRow_MLP": [],
        "Row_Mean_Baseline": [],
    }
    p7_interp_available: dict[str, bool] = {}

    for r in ROW_ORDER:
        tr_r = bmA_tr[bmA_tr["blade_row"] == r].reset_index(drop=True)
        va_r = bmA_va[bmA_va["blade_row"] == r].reset_index(drop=True)
        te_r = bmA_te[bmA_te["blade_row"] == r].reset_index(drop=True)
        coords_r = te_r[["x_m", "y_m", "z_m"]].values.astype(np.float64)
        t1_coords_ref[r] = coords_r

        # 1) ThermalPINN v2
        p_pinn = predict_pinn_v2(pinn_net, pinn_sp, te_r, device)
        record("Track1_Interpolation_BmA", r, "ThermalPINN_v2", te_r, p_pinn)
        t1_preds_by_model["ThermalPINN_v2"].append(p_pinn)

        # 2) Phase 9 selected KNN
        k_val = FROZEN_SELECTION["interpolation"][r]["k"]
        knn = KNeighborsRegressor(n_neighbors=k_val).fit(tr_r[["x_m", "y_m", "z_m"]].values, tr_r["T_K"].values)
        p_knn = knn.predict(coords_r).astype(np.float64)
        record("Track1_Interpolation_BmA", r, f"Phase9_{k_val}NN", te_r, p_knn)
        t1_preds_by_model["Phase9_KNN"].append(p_knn)

        # 3) Phase 7 Per-Row MLP reference (ONLY if checkpoint + val_loss verified!)
        ok_mlp, mlp_net, mlp_sc, mlp_info = load_and_verify_surface_mlp(
            PHASE5_CKPT_DIR / f"p7_bmA_interp_{r}_mlp.pt", tr_r, va_r
        )
        mlp_verification["benchmark_A_interpolation"][r] = mlp_info
        p7_interp_available[r] = ok_mlp
        if ok_mlp and mlp_net is not None and mlp_sc is not None:
            with torch.no_grad():
                x_t = torch.tensor(mlp_sc.transform_x(coords_r), dtype=torch.float32)
                p_mlp = mlp_sc.inverse_y(mlp_net(x_t).numpy().ravel()).astype(np.float64)
            record("Track1_Interpolation_BmA", r, "Phase7_PerRow_MLP", te_r, p_mlp)
            t1_preds_by_model["Phase7_PerRow_MLP"].append(p_mlp)

        # 4) Row-Mean Baseline (mean of Benchmark A train_df for this row)
        row_mean = float(tr_r["T_K"].mean())
        p_mean = np.full(len(te_r), row_mean, dtype=np.float64)
        record("Track1_Interpolation_BmA", r, "Row_Mean_Baseline", te_r, p_mean)
        t1_preds_by_model["Row_Mean_Baseline"].append(p_mean)

        # Coordinate alignment check
        assert np.array_equal(te_r[["x_m", "y_m", "z_m"]].values.astype(np.float64), t1_coords_ref[r])
        t1_all_true.append(te_r["T_K"].values.astype(np.float64))
        t1_all_row.append(np.full(len(te_r), r))

    y_t1 = np.concatenate(t1_all_true)
    r_t1 = np.concatenate(t1_all_row)
    var_decomps["Track1_Interpolation_BmA"] = {
        "ThermalPINN_v2": variance_decomposition(y_t1, r_t1, np.concatenate(t1_preds_by_model["ThermalPINN_v2"])),
        "Phase9_KNN": variance_decomposition(y_t1, r_t1, np.concatenate(t1_preds_by_model["Phase9_KNN"])),
        "Row_Mean_Baseline": variance_decomposition(y_t1, r_t1, np.concatenate(t1_preds_by_model["Row_Mean_Baseline"])),
    }
    if all(p7_interp_available.values()):
        var_decomps["Track1_Interpolation_BmA"]["Phase7_PerRow_MLP"] = variance_decomposition(
            y_t1, r_t1, np.concatenate(t1_preds_by_model["Phase7_PerRow_MLP"])
        )

    # --- TRACK 2A: Full Axial Extrapolation (Benchmark B, N=3,780, 945/row) ---
    # ThermalPINN v2 EXCLUDED due to 80.6% training overlap!
    # --- TRACK 2B: Jointly Held-Out Diagnostic Subset (BmB_test ∩ PINN_v2_holdout, N=734) ---
    t2b_all_true, t2b_all_row = [], []
    t2b_preds_by_model: dict[str, list[np.ndarray]] = {
        "ThermalPINN_v2": [],
        "Phase9_Selected": [],
        "Row_Mean_Baseline": [],
    }
    for r in ROW_ORDER:
        tr_r = bmB_tr[bmB_tr["blade_row"] == r].reset_index(drop=True)
        va_r = bmB_va[bmB_va["blade_row"] == r].reset_index(drop=True)
        te_r = bmB_te[bmB_te["blade_row"] == r].reset_index(drop=True)
        coords_r = te_r[["x_m", "y_m", "z_m"]].values.astype(np.float64)

        cfg = FROZEN_SELECTION["extrapolation"][r]
        if cfg["model_type"] == "knn":
            k_val = cfg["k"]
            knn = KNeighborsRegressor(n_neighbors=k_val).fit(tr_r[["x_m", "y_m", "z_m"]].values, tr_r["T_K"].values)
            p_p9 = knn.predict(coords_r).astype(np.float64)
            p9_label = f"Phase9_{k_val}NN"
        else:
            ok_mlp, mlp_net, mlp_sc, mlp_info = load_and_verify_surface_mlp(
                PHASE5_CKPT_DIR / cfg["ckpt_name"], tr_r, va_r
            )
            mlp_verification["benchmark_B_extrapolation"][r] = mlp_info
            if ok_mlp and mlp_net is not None and mlp_sc is not None:
                with torch.no_grad():
                    x_t = torch.tensor(mlp_sc.transform_x(coords_r), dtype=torch.float32)
                    p_p9 = mlp_sc.inverse_y(mlp_net(x_t).numpy().ravel()).astype(np.float64)
                p9_label = "Phase9_Independent_MLP"
            else:
                p_p9 = None
                p9_label = "Phase9_Independent_MLP_UNAVAILABLE"

        row_mean = float(tr_r["T_K"].mean())
        p_mean = np.full(len(te_r), row_mean, dtype=np.float64)

        if p_p9 is not None:
            record("Track2A_Extrapolation_BmB_Full", r, p9_label, te_r, p_p9)
        record("Track2A_Extrapolation_BmB_Full", r, "Row_Mean_Baseline", te_r, p_mean)

        # Track 2B diagnostic subset: exact intersection with PINN_v2_holdout
        mask_ho = te_r["row_uid"].isin(pinn_ho_uids).values
        assert not np.any(te_r.loc[mask_ho, "row_uid"].isin(pinn_tr_uids)), "Track 2B leaked PINN v2 train!"
        te_sub = te_r[mask_ho].reset_index(drop=True)
        p_pinn_sub = predict_pinn_v2(pinn_net, pinn_sp, te_sub, device)
        record("Track2B_Diagnostic_BmB_Intersect_PINNv2Holdout", r, "ThermalPINN_v2", te_sub, p_pinn_sub)
        t2b_preds_by_model["ThermalPINN_v2"].append(p_pinn_sub)

        if p_p9 is not None:
            p_p9_sub = p_p9[mask_ho]
            record("Track2B_Diagnostic_BmB_Intersect_PINNv2Holdout", r, p9_label, te_sub, p_p9_sub)
            t2b_preds_by_model["Phase9_Selected"].append(p_p9_sub)

        p_mean_sub = p_mean[mask_ho]
        record("Track2B_Diagnostic_BmB_Intersect_PINNv2Holdout", r, "Row_Mean_Baseline", te_sub, p_mean_sub)
        t2b_preds_by_model["Row_Mean_Baseline"].append(p_mean_sub)
        t2b_all_true.append(te_sub["T_K"].values.astype(np.float64))
        t2b_all_row.append(np.full(len(te_sub), r))

    var_decomps["Track2B_Diagnostic_BmB_Intersect_PINNv2Holdout"] = {
        "ThermalPINN_v2": variance_decomposition(
            np.concatenate(t2b_all_true), np.concatenate(t2b_all_row), np.concatenate(t2b_preds_by_model["ThermalPINN_v2"])
        ),
        "Row_Mean_Baseline": variance_decomposition(
            np.concatenate(t2b_all_true), np.concatenate(t2b_all_row), np.concatenate(t2b_preds_by_model["Row_Mean_Baseline"])
        ),
    }

    # ------------------------------------------------------------------
    # 5. Cross-check against Phase 9 Registry metrics (sanity audit)
    # ------------------------------------------------------------------
    reg_entries = json.loads(PHASE9_REGISTRY.read_text(encoding="utf-8"))
    reg_diffs = []
    for entry in reg_entries:
        track = "Track1_Interpolation_BmA" if entry["task"] == "interpolation" else "Track2A_Extrapolation_BmB_Full"
        row_name = entry["blade_row"]
        match = [
            s for s in summary_rows
            if s["track"] == track and s["blade_row"] == row_name and s["model"].startswith("Phase9_")
        ]
        assert len(match) == 1, f"Expected 1 match for {track}/{row_name}, got {len(match)}"
        m = match[0]
        rm = entry["validation_metrics"]
        reg_diffs.append({
            "task": entry["task"],
            "blade_row": row_name,
            "model": m["model"],
            "mae_abs_diff_K": abs(m["mae_K"] - rm["MAE_K"]),
            "rmse_abs_diff_K": abs(m["rmse_K"] - rm["RMSE_K"]),
            "r2_abs_diff": abs(m["r2"] - rm["R2"]),
        })

    # ------------------------------------------------------------------
    # 6. Write Outputs (only inside results/validation/)
    # ------------------------------------------------------------------
    summary_df = pd.DataFrame(summary_rows)
    preds_df = pd.concat(pred_records, ignore_index=True)

    summary_csv_path = OUT_DIR / "unified_benchmark_summary.csv"
    preds_csv_path = OUT_DIR / "unified_benchmark_predictions.csv"
    summary_json_path = OUT_DIR / "unified_benchmark_summary.json"

    summary_df.to_csv(summary_csv_path, index=False)
    preds_df.to_csv(preds_csv_path, index=False)

    payload = {
        "benchmark_name": "AeroTwin Week 4 Unified Scientific Validation Benchmark",
        "scientific_scope": (
            "Steady-state adiabatic gas-phase CFD surface StaticTemperature[K] only "
            "(sol_time=0.0, WallTemperature[K]=0.0). NOT validated solid-blade temperature, "
            "transient heating, or thermal stress."
        ),
        "bias_convention": "Mean_Bias_K = mean(pred_K - actual_K)",
        "environment_and_fingerprints": env_info,
        "pinn_v2_verification": {
            "model_config": pinn_cfg,
            "parameter_count": int(sum(p.numel() for p in pinn_net.parameters())),
            "checkpoint_weights_exact_match": True,
            "scaler_matches_metadata": True,
            "scaler_x_min_max_diff": max_xmin_diff,
            "scaler_x_max_max_diff": max_xmax_diff,
        },
        "mlp_checkpoint_verification": mlp_verification,
        "split_integrity_checks": integrity_checks,
        "phase9_registry_reproduction_check": reg_diffs,
        "track_2_exclusion_note": (
            "ThermalPINN_v2 is EXCLUDED from Track2A_Extrapolation_BmB_Full because "
            f"{integrity_checks['benchmark_B_extrapolation']['test_in_pinn_v2_train']}/3780 "
            f"({100.0 * integrity_checks['benchmark_B_extrapolation']['test_in_pinn_v2_train'] / 3780:.2f}%) "
            "of Benchmark B test coordinates were in PINN v2's training set. "
            "Track2B_Diagnostic_BmB_Intersect_PINNv2Holdout evaluates only the jointly held-out "
            "734-node intersection and is NOT pure axial extrapolation for ThermalPINN_v2."
        ),
        "variance_decompositions": var_decomps,
        "metrics_table": summary_rows,
    }
    summary_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 7. Concise Console Summary
    # ------------------------------------------------------------------
    print("ALL INTEGRITY ASSERTIONS PASSED.")
    print(f"Saved: {summary_json_path}")
    print(f"Saved: {summary_csv_path}")
    print(f"Saved: {preds_csv_path} ({len(preds_df)} rows)")
    print("\n--- Phase 7 MLP Checkpoint Verification ---")
    for bm, rows in mlp_verification.items():
        for r, info in rows.items():
            print(f"  {bm} | {r:8s} | verified={info['verified']} | diff={info.get('val_loss_abs_diff', 'N/A'):.3e} | epoch={info.get('best_epoch')}")
    print("\n--- Phase 9 Registry Max Diffs ---")
    print("  max |dMAE| =", f"{max(x['mae_abs_diff_K'] for x in reg_diffs):.3e} K")
    print("  max |dRMSE|=", f"{max(x['rmse_abs_diff_K'] for x in reg_diffs):.3e} K")
    print("  max |dR2|  =", f"{max(x['r2_abs_diff'] for x in reg_diffs):.3e}")
    print("\n--- Metrics Table ---")
    cols = ["track", "blade_row", "model", "n", "mae_K", "rmse_K", "r2", "mean_bias_K", "p95_abs_err_K"]
    print(summary_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n--- Variance Decomposition (Track 1 Interpolation) ---")
    for m, vd in var_decomps["Track1_Interpolation_BmA"].items():
        print(f"  {m:18s}: global_R2={vd['global_r2']:.6f} | within_row_R2={vd['pooled_within_row_r2']:.4f} | between={vd['between_rows_pct']:.3f}% | within={vd['within_rows_pct']:.3f}%")


if __name__ == "__main__":
    main()
