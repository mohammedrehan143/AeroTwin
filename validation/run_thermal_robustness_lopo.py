"""AeroTwin Stage 2 — Leave-One-Plane-Out (LOPO) Robustness Validation for Thermal PINN.

Because thermal_adv_diff_pinn_v1.pt was trained using X/D=3.0 and X/D=6.0 (it only
held out X/D in [3.8, 4.2]), evaluating it directly on 3.0 or 6.0 would be data
leakage. This script preserves v1 and all velocity checkpoints untouched (SHA-256
verified before & after) and trains SEPARATE validation models with the EXACT same
architecture, optimizer, weights, and seed=42 for:
  - Experiment A: Hold out X/D in [2.8, 3.2] (plane X/D = 3.0)
  - Experiment B: Hold out X/D in [5.8, 6.2] (plane X/D = 6.0)

Saves all outputs strictly under: results/fluid_thermal_pinn/thermal_robustness_v1/
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.thermal_advection_diffusion_pinn import (  # noqa: E402
    VERIFIED_WIRE_OFFSETS_D,
    ThermalAdvectionDiffusionPINN3D,
    advection_diffusion_residual_3d,
    anemometry_to_piv_thermal_coords,
    assert_velocity_model_unchanged,
    load_frozen_br_velocity_pinn,
)

ANEM_ZIP = ROOT / "Anemometry_data.zip"
BASE_RES = ROOT / "results" / "fluid_thermal_pinn"
VEL_CKPT = BASE_RES / "br_conditioned" / "br_conditioned_fourier_pinn_3d.pt"
V1_METRICS_PATH = BASE_RES / "thermal_pinn_v1" / "validation_metrics.json"
PRESERVED_CKPTS = [
    BASE_RES / "piv_3d_br1" / "piv_3d_br1_fourier_pinn_v2.pt",
    BASE_RES / "cross_br_generalization" / "cross_br_fourier_pinn_br1_only.pt",
    VEL_CKPT,
    BASE_RES / "thermal_pinn_v1" / "thermal_adv_diff_pinn_v1.pt",
]
OUT_DIR = BASE_RES / "thermal_robustness_v1"
PLOT_DIR = OUT_DIR / "plots"

SEED = 42


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_dat(raw: bytes) -> pd.DataFrame:
    lines = raw.decode("utf-8", errors="replace").splitlines()
    vars_, rows, in_v = [], [], False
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
            continue
        if any(s.upper().startswith(k) for k in ("TITLE", "STRANDID", "NODES=", "DATAPACKING", "DT=", "I=", "J=", "K=", "F=")):
            continue
        parts = s.split()
        if vars_ and len(parts) == len(vars_):
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                pass
    return pd.DataFrame(rows, columns=vars_)


def metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    err = yp - yt
    sst = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "n": int(len(yt)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - np.sum(err ** 2) / sst) if sst > 0 else float("nan"),
        "bias": float(np.mean(err)),
        "p95_abs_err": float(np.percentile(np.abs(err), 95)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 1: Record SHA-256 of ALL 4 preserved checkpoints
    hashes_before = {p.name: sha256_file(p) for p in PRESERVED_CKPTS}
    print("=== PHASE 1: PRESERVED CHECKPOINT HASHES (BEFORE) ===")
    for k, v in hashes_before.items():
        print(f"  {k}: {v[:16]}")

    # Phase 2: Load & audit exact X/D plane coverage
    files_spec = [
        ("xTprobe centerline BR=1 - website.dat", 1.0, "centerline"),
        ("xTprobe centerline BR=2 - website.dat", 2.0, "centerline"),
        ("xTprobe xplanes BR=1 - website.dat", 1.0, "xplanes"),
        ("xTprobe xplanes BR=2 - website.dat", 2.0, "xplanes"),
    ]
    frames = []
    coverage_audit: dict[str, dict] = {}
    with zipfile.ZipFile(ANEM_ZIP, "r") as zf:
        for member, br_val, kind in files_spec:
            d = parse_dat(zf.read(member))
            dz = float((d["z/D_temperature"] - d["z/D"]).mean())
            assert abs(dz - VERIFIED_WIRE_OFFSETS_D[member]) < 0.002
            xyz_piv = anemometry_to_piv_thermal_coords(
                d["x/D"].values, d["y/D"].values, d["z/D_temperature"].values
            )
            sub = pd.DataFrame({
                "source_file": member,
                "source_kind": kind,
                "BR": br_val,
                "X_piv": xyz_piv[:, 0],
                "Y_piv": xyz_piv[:, 1],
                "Z_piv": xyz_piv[:, 2],
                "theta": d["theta"].values,
            })
            frames.append(sub)
            x_rounded = sub["X_piv"].round(3)
            uniq_x = sorted(x_rounded.unique().tolist())
            coverage_audit[member] = {
                "rows": int(len(sub)),
                "n_unique_x_over_d": int(len(uniq_x)),
                "has_exact_3.0": bool(3.0 in uniq_x),
                "has_exact_6.0": bool(6.0 in uniq_x),
                "counts_near_3.0_band": int(((sub["X_piv"] >= 2.8) & (sub["X_piv"] <= 3.2)).sum()),
                "counts_near_6.0_band": int(((sub["X_piv"] >= 5.8) & (sub["X_piv"] <= 6.2)).sum()),
                "x_planes_sample": uniq_x[:15],
            }
            print(f"  [{member}] rows={len(sub):4d} | n_x={len(uniq_x):2d} | near_3.0={coverage_audit[member]['counts_near_3.0_band']:3d} | near_6.0={coverage_audit[member]['counts_near_6.0_band']:3d}")

    df_all = pd.concat(frames, ignore_index=True)
    df_all["coord_uid"] = (
        df_all["BR"].astype(str) + "_"
        + df_all["X_piv"].round(4).astype(str) + "_"
        + df_all["Y_piv"].round(4).astype(str) + "_"
        + df_all["Z_piv"].round(4).astype(str)
    )

    vel_model, vel_snap = load_frozen_br_velocity_pinn(VEL_CKPT)
    vcfg = vel_model.model_config

    experiments = [
        ("X3_holdout", 2.8, 3.2, 3.0),
        ("X6_holdout", 5.8, 6.2, 6.0),
    ]

    all_metrics: dict[str, dict] = {}
    all_residuals: dict[str, dict] = {}
    all_splits: dict[str, dict] = {}
    parity_cache: dict[str, dict] = {}

    for exp_name, x_lo, x_hi, x_center in experiments:
        print(f"\n================ EXPERIMENT: {exp_name} (X/D in [{x_lo}, {x_hi}]) ================")
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        is_te = (df_all["X_piv"] >= x_lo) & (df_all["X_piv"] <= x_hi)
        tr_df = df_all[~is_te].reset_index(drop=True)
        te_df = df_all[is_te].reset_index(drop=True)
        dup_ov = len(set(tr_df["coord_uid"]) & set(te_df["coord_uid"]))
        assert dup_ov == 0, f"{exp_name} duplicate overlap={dup_ov}"
        assert len(te_df) > 0, f"{exp_name} empty test set!"

        all_splits[exp_name] = {
            "band_X_over_D": [x_lo, x_hi],
            "train_count": int(len(tr_df)),
            "test_count": int(len(te_df)),
            "duplicate_overlap": int(dup_ov),
            "test_by_br_kind": {f"BR={int(b)}_{k}": int(v) for (b, k), v in te_df.groupby(["BR", "source_kind"]).size().items()},
        }

        xyz_min = tr_df[["X_piv", "Y_piv", "Z_piv"]].min().values
        xyz_max = tr_df[["X_piv", "Y_piv", "Z_piv"]].max().values
        th_mean = float(tr_df["theta"].mean())
        th_std = float(tr_df["theta"].std())

        t0 = time.perf_counter()
        th_model = ThermalAdvectionDiffusionPINN3D(
            xyz_min=xyz_min, xyz_max=xyz_max, br_min=1.0, br_max=2.0,
            theta_mean=th_mean, theta_std=th_std,
            hidden_dim=96, num_layers=4, n_freqs=24, freq_scale=1.8, init_inv_pe=0.02, seed=SEED,
        )
        tr_xyz_t = torch.tensor(tr_df[["X_piv", "Y_piv", "Z_piv"]].values, dtype=torch.float32)
        tr_br_t = torch.tensor(tr_df["BR"].values, dtype=torch.float32)
        tr_th_t = torch.tensor(tr_df["theta"].values, dtype=torch.float32)

        col_min = np.array([max(float(xyz_min[i]), vcfg["xyz_min"][i]) for i in range(3)])
        col_max = np.array([min(float(xyz_max[i]), vcfg["xyz_max"][i]) for i in range(3)])

        rng = np.random.default_rng(SEED)
        opt = torch.optim.Adam(th_model.parameters(), lr=3e-3)
        n_epochs = 1000
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
        W_DATA, W_PDE = 10.0, 0.25

        for ep in range(n_epochs):
            opt.zero_grad()
            tp = th_model(tr_xyz_t, tr_br_t)
            l_data = torch.mean(((tp - th_mean) / th_std - (tr_th_t - th_mean) / th_std) ** 2)
            xc = rng.uniform(col_min, col_max, size=(384, 3))
            brc = rng.choice([1.0, 2.0], size=384)
            e_res, inv_pe = advection_diffusion_residual_3d(
                th_model, vel_model,
                torch.tensor(xc, dtype=torch.float32, requires_grad=True),
                torch.tensor(brc, dtype=torch.float32),
            )
            l_pde = torch.mean(e_res ** 2)
            loss = W_DATA * l_data + W_PDE * l_pde
            loss.backward()
            torch.nn.utils.clip_grad_norm_(th_model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ep % 250 == 0 or ep == n_epochs - 1:
                print(f"  ep={ep:4d} | total={loss.item():.5f} | data={l_data.item():.5f} | pde={l_pde.item():.5f} | 1/Pe={inv_pe.item():.4f}")

        elapsed_s = time.perf_counter() - t0
        assert_velocity_model_unchanged(vel_model, vel_snap)

        # Save separate LOPO checkpoint (never touching v1!)
        torch.save({
            "model_state_dict": th_model.state_dict(),
            "model_config": th_model.model_config,
            "experiment": exp_name,
            "holdout_band_X_over_D": [x_lo, x_hi],
            "seed": SEED,
        }, str(OUT_DIR / f"thermal_lopo_{exp_name}.pt"))

        th_model.eval()
        X_tr_4d = tr_df[["X_piv", "Y_piv", "Z_piv", "BR"]].values
        y_tr = tr_df["theta"].values
        knn_u = KNeighborsRegressor(n_neighbors=5, weights="uniform").fit(X_tr_4d, y_tr)
        knn_idw = KNeighborsRegressor(n_neighbors=8, weights="distance").fit(X_tr_4d, y_tr)

        X_te_4d = te_df[["X_piv", "Y_piv", "Z_piv", "BR"]].values
        with torch.no_grad():
            te_pinn = th_model(
                torch.tensor(te_df[["X_piv", "Y_piv", "Z_piv"]].values, dtype=torch.float32),
                torch.tensor(te_df["BR"].values, dtype=torch.float32),
            ).numpy()
        te_knn = knn_u.predict(X_te_4d)
        te_idw = knn_idw.predict(X_te_4d)
        parity_cache[exp_name] = {
            "df": te_df.copy(), "pinn": te_pinn, "x_center": x_center, "elapsed_s": elapsed_s,
        }

        all_metrics[exp_name] = {}
        all_residuals[exp_name] = {}
        for br_val in [1.0, 2.0]:
            bm = te_df["BR"].values == br_val
            yt = te_df.loc[bm, "theta"].values
            all_metrics[exp_name][f"BR={int(br_val)}"] = {
                "Thermal_PINN_3D": metrics(yt, te_pinn[bm]),
                "Baseline_IDW_Interp": metrics(yt, te_idw[bm]),
                "Baseline_5NN_4D": metrics(yt, te_knn[bm]),
            }
            print(f"  [BR={int(br_val)}] n={len(yt):3d} | PINN R2={all_metrics[exp_name][f'BR={int(br_val)}']['Thermal_PINN_3D']['r2']:+.4f} RMSE={all_metrics[exp_name][f'BR={int(br_val)}']['Thermal_PINN_3D']['rmse']:.4f} | IDW R2={all_metrics[exp_name][f'BR={int(br_val)}']['Baseline_IDW_Interp']['r2']:+.4f} RMSE={all_metrics[exp_name][f'BR={int(br_val)}']['Baseline_IDW_Interp']['rmse']:.4f} | 5NN RMSE={all_metrics[exp_name][f'BR={int(br_val)}']['Baseline_5NN_4D']['rmse']:.4f}")

            # Residual evaluation inside overlapping PIV box, split by jet core (Y<=1.5) vs outer (Y>1.5)
            in_box = bm & (
                (te_df["X_piv"] >= col_min[0]) & (te_df["X_piv"] <= col_max[0])
                & (te_df["Y_piv"] >= col_min[1]) & (te_df["Y_piv"] <= col_max[1])
                & (te_df["Z_piv"] >= col_min[2]) & (te_df["Z_piv"] <= col_max[2])
            ).values
            if in_box.sum() > 0:
                tx = torch.tensor(te_df.loc[in_box, ["X_piv", "Y_piv", "Z_piv"]].values, dtype=torch.float32, requires_grad=True)
                tb = torch.tensor(te_df.loc[in_box, "BR"].values, dtype=torch.float32)
                er, pe_f = advection_diffusion_residual_3d(th_model, vel_model, tx, tb)
                ea = er.detach().abs().numpy()
                yv = te_df.loc[in_box, "Y_piv"].values
                jet_m = yv <= 1.5
                out_m = ~jet_m
                all_residuals[exp_name][f"BR={int(br_val)}"] = {
                    "n_in_piv_box": int(in_box.sum()),
                    "mean_abs": float(ea.mean()),
                    "median_abs": float(np.median(ea)),
                    "p95_abs": float(np.percentile(ea, 95)),
                    "jet_core_Y_le_1.5_mean_abs": float(ea[jet_m].mean()) if jet_m.any() else None,
                    "outer_Y_gt_1.5_mean_abs": float(ea[out_m].mean()) if out_m.any() else None,
                    "learned_inv_pe_eff": float(pe_f.item()),
                    "implied_pe_eff": float(1.0 / max(float(pe_f.item()), 1e-12)),
                }

    # Load original v1 X/D=4.0 metrics for side-by-side comparison (read-only!)
    v1_m = json.loads(V1_METRICS_PATH.read_text(encoding="utf-8"))["held_out_metrics"]

    # Phase 6: 300 DPI Plots
    # Plot 1: Cross-plane RMSE & R2 comparison across X/D = 3.0, 4.0 (v1), 6.0
    planes_lbl = ["X/D=3.0\n(LOPO)", "X/D=4.0\n(v1 orig)", "X/D=6.0\n(LOPO)"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    xp = np.arange(3)
    w = 0.26
    for bi, br_k in enumerate(["BR=1", "BR=2"]):
        rmse_pinn = [
            all_metrics["X3_holdout"][br_k]["Thermal_PINN_3D"]["rmse"],
            v1_m[br_k]["Thermal_PINN_3D"]["rmse"],
            all_metrics["X6_holdout"][br_k]["Thermal_PINN_3D"]["rmse"],
        ]
        rmse_idw = [
            all_metrics["X3_holdout"][br_k]["Baseline_IDW_Interp"]["rmse"],
            v1_m[br_k]["Baseline_IDW_Interp"]["rmse"],
            all_metrics["X6_holdout"][br_k]["Baseline_IDW_Interp"]["rmse"],
        ]
        rmse_knn = [
            all_metrics["X3_holdout"][br_k]["Baseline_5NN_4D"]["rmse"],
            v1_m[br_k]["Baseline_5NN_4D"]["rmse"],
            all_metrics["X6_holdout"][br_k]["Baseline_5NN_4D"]["rmse"],
        ]
        axes[bi].bar(xp - w, rmse_pinn, w, label="Thermal PINN 3D")
        axes[bi].bar(xp, rmse_idw, w, label="IDW Interp")
        axes[bi].bar(xp + w, rmse_knn, w, label="5-NN (4D)")
        axes[bi].set_xticks(xp)
        axes[bi].set_xticklabels(planes_lbl)
        axes[bi].set_title(f"{br_k} Held-Out Plane RMSE (lower = better)")
        axes[bi].set_ylabel("theta RMSE")
        axes[bi].grid(axis="y", alpha=0.3)
        axes[bi].legend(fontsize=8)
    plt.suptitle("Thermal PINN LOPO Spatial Generalization: X/D = 3.0 vs 4.0 (v1) vs 6.0")
    plt.tight_layout()
    plt.savefig(str(PLOT_DIR / "lopo_rmse_comparison_x3_x4_x6.png"), dpi=300)
    plt.close(fig)

    # Plot 2: Parity plots for X/D=3.0 and X/D=6.0 (BR=1 & BR=2)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9), sharex=True, sharey=True)
    for ri, exp_name in enumerate(["X3_holdout", "X6_holdout"]):
        df_e = parity_cache[exp_name]["df"]
        yp_e = parity_cache[exp_name]["pinn"]
        xc = parity_cache[exp_name]["x_center"]
        for ci, br_val in enumerate([1.0, 2.0]):
            bm = df_e["BR"].values == br_val
            yt = df_e.loc[bm, "theta"].values
            yp = yp_e[bm]
            m = all_metrics[exp_name][f"BR={int(br_val)}"]["Thermal_PINN_3D"]
            axes[ri, ci].scatter(yt, yp, s=14, alpha=0.65)
            axes[ri, ci].plot([-0.05, 0.95], [-0.05, 0.95], "r--", lw=1)
            axes[ri, ci].set_title(f"X/D={xc:.1f} | BR={int(br_val)} (n={m['n']})\nR²={m['r2']:+.3f}, RMSE={m['rmse']:.4f}")
            axes[ri, ci].set_xlabel("Measured theta")
            axes[ri, ci].set_ylabel("Predicted theta")
            axes[ri, ci].grid(alpha=0.3)
    plt.suptitle("LOPO Held-Out Parity Plots (Separate Validation Models)", fontsize=13)
    plt.tight_layout()
    plt.savefig(str(PLOT_DIR / "lopo_parity_x3_x6.png"), dpi=300)
    plt.close(fig)

    # Verify ALL 4 preserved checkpoints are bit-identical
    hashes_after = {p.name: sha256_file(p) for p in PRESERVED_CKPTS}
    assert hashes_before == hashes_after, "Preserved checkpoint hash changed!"
    print("\n=== PHASE 1: ALL 4 PRESERVED CHECKPOINTS UNCHANGED ===")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "milestone": "Stage 2 Thermal PINN LOPO Robustness Validation (X/D=3.0 & X/D=6.0)",
        "preserved_checkpoint_hashes": {"before": hashes_before, "after": hashes_after, "all_unchanged": True},
        "dataset_coverage_audit": coverage_audit,
        "split_manifests": all_splits,
        "lopo_metrics": all_metrics,
        "original_v1_x4_metrics_reference": v1_m,
        "physics_residual_report": all_residuals,
        "pe_eff_note": "Learned scalar 1/Pe_eff is an effective turbulent closure, NOT molecular thermal diffusivity.",
    }
    (OUT_DIR / "thermal_robustness_verdict.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'thermal_robustness_verdict.json'}")
    print("\n=== RESIDUAL REPORT BY PLANE, BR & JET CORE ===")
    print(json.dumps(all_residuals, indent=2))


if __name__ == "__main__":
    main()
