"""AeroTwin Stage 2 — One-Way Coupled 3D Thermal Advection-Diffusion PINN Experiment.

Trains ThermalAdvectionDiffusionPINN3D on real NASA Anemometry theta measurements
(using exact per-file z/D_temperature wire offsets and verified (x, z_temp, +y)
axis transform), one-way coupled to the FROZEN BR-conditioned 3D PIV velocity PINN.

Saves all outputs strictly under: results/fluid_thermal_pinn/thermal_pinn_v1/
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
ALL_VEL_CKPTS = [
    BASE_RES / "piv_3d_br1" / "piv_3d_br1_fourier_pinn_v2.pt",
    BASE_RES / "cross_br_generalization" / "cross_br_fourier_pinn_br1_only.pt",
    VEL_CKPT,
]
EXPECTED_HASHES = {
    "piv_3d_br1_fourier_pinn_v2.pt": "29a868d5898ecc4a",
    "cross_br_fourier_pinn_br1_only.pt": "635f8a470e65c5ff",
    "br_conditioned_fourier_pinn_3d.pt": "8bcc2dcf4e860387",
}
OUT_DIR = BASE_RES / "thermal_pinn_v1"
PLOT_DIR = OUT_DIR / "plots"

SEED = 42


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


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

    # 1. Verify all 3 velocity checkpoint hashes before starting
    for p in ALL_VEL_CKPTS:
        h = sha256_short(p)
        assert h == EXPECTED_HASHES[p.name], f"Hash mismatch for {p.name}: {h}"
    print("All 3 existing velocity checkpoint SHA-256 hashes verified OK.")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # 2. Load & verify ALL 4 real NASA Anemometry files with exact per-file wire offset
    files_spec = [
        ("xTprobe centerline BR=1 - website.dat", 1.0, "centerline"),
        ("xTprobe centerline BR=2 - website.dat", 2.0, "centerline"),
        ("xTprobe xplanes BR=1 - website.dat", 1.0, "xplanes"),
        ("xTprobe xplanes BR=2 - website.dat", 2.0, "xplanes"),
    ]
    frames = []
    with zipfile.ZipFile(ANEM_ZIP, "r") as zf:
        for member, br_val, kind in files_spec:
            d = parse_dat(zf.read(member))
            dz = float((d["z/D_temperature"] - d["z/D"]).mean())
            exp_dz = VERIFIED_WIRE_OFFSETS_D[member]
            assert abs(dz - exp_dz) < 0.002, f"{member} wire offset {dz:.4f} != expected {exp_dz:.4f}"
            xyz_piv = anemometry_to_piv_thermal_coords(
                d["x/D"].values, d["y/D"].values, d["z/D_temperature"].values
            )
            frames.append(pd.DataFrame({
                "source_file": member,
                "source_kind": kind,
                "BR": br_val,
                "X_piv": xyz_piv[:, 0],
                "Y_piv": xyz_piv[:, 1],
                "Z_piv": xyz_piv[:, 2],
                "theta": d["theta"].values,
                "rho": d["rho"].values,
                "wire_offset_D": dz,
            }))
    df_all = pd.concat(frames, ignore_index=True)
    # Deduplicate exact (BR, X_piv, Y_piv, Z_piv) coordinates if any (keep mean theta)
    df_all["coord_uid"] = (
        df_all["BR"].astype(str) + "_"
        + df_all["X_piv"].round(4).astype(str) + "_"
        + df_all["Y_piv"].round(4).astype(str) + "_"
        + df_all["Z_piv"].round(4).astype(str)
    )
    print(f"Loaded {len(df_all)} Anemometry thermal records (unique coord_uid={df_all['coord_uid'].nunique()}).")

    # 3. Leakage-free spatial holdout: hold out ENTIRE x/D in [3.8, 4.2] across BOTH xplanes & centerline
    is_test = (df_all["X_piv"] >= 3.8) & (df_all["X_piv"] <= 4.2)
    tr_df = df_all[~is_test].reset_index(drop=True)
    te_df = df_all[is_test].reset_index(drop=True)
    dup_overlap = len(set(tr_df["coord_uid"]) & set(te_df["coord_uid"]))
    assert dup_overlap == 0, f"Leakage detected: {dup_overlap} duplicate coords across train/test!"
    print(f"Split: train={len(tr_df)} | held_out_test={len(te_df)} (X/D in [3.8, 4.2]) | duplicate_overlap={dup_overlap}")

    # 4. Load & freeze verified BR-conditioned 3D PIV velocity PINN
    vel_model, vel_snap = load_frozen_br_velocity_pinn(VEL_CKPT)
    vcfg = vel_model.model_config

    # Fit thermal scaling strictly on training data ONLY
    xyz_min = tr_df[["X_piv", "Y_piv", "Z_piv"]].min().values
    xyz_max = tr_df[["X_piv", "Y_piv", "Z_piv"]].max().values
    th_mean = float(tr_df["theta"].mean())
    th_std = float(tr_df["theta"].std())

    t0 = time.perf_counter()
    th_model = ThermalAdvectionDiffusionPINN3D(
        xyz_min=xyz_min,
        xyz_max=xyz_max,
        br_min=1.0,
        br_max=2.0,
        theta_mean=th_mean,
        theta_std=th_std,
        hidden_dim=96,
        num_layers=4,
        n_freqs=24,
        freq_scale=1.8,
        init_inv_pe=0.02,
        seed=SEED,
    )

    tr_xyz_t = torch.tensor(tr_df[["X_piv", "Y_piv", "Z_piv"]].values, dtype=torch.float32)
    tr_br_t = torch.tensor(tr_df["BR"].values, dtype=torch.float32)
    tr_th_t = torch.tensor(tr_df["theta"].values, dtype=torch.float32)

    # Collocation box STRICTLY inside overlapping PIV velocity bounds so vel_model never extrapolates!
    col_min = np.array([
        max(float(xyz_min[0]), vcfg["xyz_min"][0]),
        max(float(xyz_min[1]), vcfg["xyz_min"][1]),
        max(float(xyz_min[2]), vcfg["xyz_min"][2]),
    ])
    col_max = np.array([
        min(float(xyz_max[0]), vcfg["xyz_max"][0]),
        min(float(xyz_max[1]), vcfg["xyz_max"][1]),
        min(float(xyz_max[2]), vcfg["xyz_max"][2]),
    ])

    # Pre-training residual & gradient sanity check
    rng = np.random.default_rng(SEED)
    xc0 = rng.uniform(col_min, col_max, size=(256, 3))
    br0 = rng.choice([1.0, 2.0], size=256)
    r0, pe0 = advection_diffusion_residual_3d(
        th_model, vel_model, torch.tensor(xc0, dtype=torch.float32, requires_grad=True), torch.tensor(br0, dtype=torch.float32)
    )
    assert torch.all(torch.isfinite(r0)), "Non-finite initial energy residual!"
    print(f"Pre-train sanity: mean |E_res|={float(r0.detach().abs().mean()):.4f}, init 1/Pe_eff={float(pe0):.4f}")

    # 5. Train Thermal PINN (velocity model strictly frozen!)
    opt = torch.optim.Adam(th_model.parameters(), lr=3e-3)
    n_epochs = 1000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    W_DATA, W_PDE = 10.0, 0.25
    history = []

    for ep in range(n_epochs):
        opt.zero_grad()
        th_pred = th_model(tr_xyz_t, tr_br_t)
        l_data = torch.mean(((th_pred - th_mean) / th_std - (tr_th_t - th_mean) / th_std) ** 2)

        xc = rng.uniform(col_min, col_max, size=(384, 3))
        brc = rng.choice([1.0, 2.0], size=384)
        e_res, inv_pe = advection_diffusion_residual_3d(
            th_model, vel_model, torch.tensor(xc, dtype=torch.float32, requires_grad=True), torch.tensor(brc, dtype=torch.float32)
        )
        l_pde = torch.mean(e_res ** 2)
        loss = W_DATA * l_data + W_PDE * l_pde
        loss.backward()
        torch.nn.utils.clip_grad_norm_(th_model.parameters(), 1.0)
        opt.step()
        sched.step()

        if ep % 100 == 0 or ep == n_epochs - 1:
            row = {
                "epoch": ep,
                "total": float(loss.item()),
                "data_norm": float(l_data.item()),
                "energy_pde": float(l_pde.item()),
                "inv_pe_eff": float(inv_pe.item()),
            }
            history.append(row)
            print(f"[Thermal-3D] ep={ep:4d} | total={row['total']:.5f} | data={row['data_norm']:.5f} | pde={row['energy_pde']:.5f} | 1/Pe={row['inv_pe_eff']:.4f}")

    elapsed_s = time.perf_counter() - t0
    assert_velocity_model_unchanged(vel_model, vel_snap)
    for p in ALL_VEL_CKPTS:
        assert sha256_short(p) == EXPECTED_HASHES[p.name]
    print("CONFIRMED: Frozen velocity model weights bit-identical after thermal training.")

    # Save checkpoint
    ckpt_out = OUT_DIR / "thermal_adv_diff_pinn_v1.pt"
    torch.save({
        "model_state_dict": th_model.state_dict(),
        "model_config": th_model.model_config,
        "weights": {"data": W_DATA, "energy_pde": W_PDE},
        "seed": SEED,
        "velocity_checkpoint_sha256": EXPECTED_HASHES["br_conditioned_fourier_pinn_3d.pt"],
        "provenance": "one_way_coupled_PIV_vel_and_Anemometry_theta_BR1_BR2",
    }, str(ckpt_out))

    # 6. Held-out Evaluation & Baselines (5-NN & IDW distance-weighted interpolation)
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

    eval_by_br: dict[str, dict] = {}
    for br_val in [1.0, 2.0]:
        bm = te_df["BR"].values == br_val
        yt = te_df.loc[bm, "theta"].values
        eval_by_br[f"BR={int(br_val)}"] = {
            "Thermal_PINN_3D": metrics(yt, te_pinn[bm]),
            "Baseline_5NN_4D": metrics(yt, te_knn[bm]),
            "Baseline_IDW_Interp": metrics(yt, te_idw[bm]),
        }

    # Held-out energy-equation residual distribution (inside overlapping PIV box!)
    in_box = (
        (te_df["X_piv"] >= col_min[0]) & (te_df["X_piv"] <= col_max[0])
        & (te_df["Y_piv"] >= col_min[1]) & (te_df["Y_piv"] <= col_max[1])
        & (te_df["Z_piv"] >= col_min[2]) & (te_df["Z_piv"] <= col_max[2])
    ).values
    te_box_xyz = torch.tensor(te_df.loc[in_box, ["X_piv", "Y_piv", "Z_piv"]].values, dtype=torch.float32, requires_grad=True)
    te_box_br = torch.tensor(te_df.loc[in_box, "BR"].values, dtype=torch.float32)
    e_res_te, inv_pe_f = advection_diffusion_residual_3d(th_model, vel_model, te_box_xyz, te_box_br)
    e_abs = e_res_te.detach().abs().numpy()
    pde_report = {
        "n_eval_in_piv_box": int(in_box.sum()),
        "mean_abs_energy_res": float(e_abs.mean()),
        "median_abs_energy_res": float(np.median(e_abs)),
        "p95_abs_energy_res": float(np.percentile(e_abs, 95)),
        "learned_inv_pe_eff": float(inv_pe_f.item()),
        "implied_pe_eff": float(1.0 / max(float(inv_pe_f.item()), 1e-12)),
    }

    # 7. Save 300 DPI plots
    # Parity plot (BR=1 & BR=2 held-out theta)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    for idx_b, br_val in enumerate([1.0, 2.0]):
        bm = te_df["BR"].values == br_val
        yt = te_df.loc[bm, "theta"].values
        yp = te_pinn[bm]
        m = eval_by_br[f"BR={int(br_val)}"]["Thermal_PINN_3D"]
        axes[idx_b].scatter(yt, yp, s=16, alpha=0.65)
        axes[idx_b].plot([-0.05, 0.95], [-0.05, 0.95], "r--", lw=1)
        axes[idx_b].set_title(f"BR={int(br_val)} Held-Out theta (X/D≈4.0, N={len(yt)})\nR²={m['r2']:.3f}, RMSE={m['rmse']:.3f}")
        axes[idx_b].set_xlabel("Measured Anemometry theta")
        axes[idx_b].set_ylabel("Predicted theta (PINN)")
        axes[idx_b].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PLOT_DIR / "thermal_pinn_held_out_parity.png"), dpi=300)
    plt.close(fig)

    # Cross-plane predicted theta slice at X/D = 4.0 (BR=1 vs BR=2)
    gz_lin = np.linspace(-1.9, 1.9, 60)
    gy_lin = np.linspace(0.13, 3.0, 50)
    ZZ, YY = np.meshgrid(gz_lin, gy_lin)
    pts_sl = np.column_stack([np.full(ZZ.size, 4.0), YY.ravel(), ZZ.ravel()])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True, sharey=True)
    for idx_b, br_val in enumerate([1.0, 2.0]):
        with torch.no_grad():
            th_sl = th_model(
                torch.tensor(pts_sl, dtype=torch.float32),
                torch.full((len(pts_sl),), br_val, dtype=torch.float32),
            ).numpy().reshape(YY.shape)
        im = axes[idx_b].pcolormesh(ZZ, YY, th_sl, shading="auto", cmap="turbo", vmin=0.0, vmax=0.85)
        bm = (te_df["BR"].values == br_val) & (np.abs(te_df["X_piv"].values - 4.0) <= 0.2)
        axes[idx_b].scatter(te_df.loc[bm, "Z_piv"], te_df.loc[bm, "Y_piv"], c=te_df.loc[bm, "theta"], cmap="turbo", vmin=0.0, vmax=0.85, edgecolors="k", linewidths=0.35, s=16)
        axes[idx_b].set_title(f"Predicted theta Field vs Held-Out Pts (BR={int(br_val)}, X/D=4.0)")
        axes[idx_b].set_xlabel("Z_PIV (spanwise)")
        axes[idx_b].set_ylabel("Y_PIV (wall-normal)")
        plt.colorbar(im, ax=axes[idx_b], label="theta")
    plt.tight_layout()
    plt.savefig(str(PLOT_DIR / "thermal_pinn_x4_cross_plane.png"), dpi=300)
    plt.close(fig)

    # Save manifests & reports
    split_manifest = {
        "holdout_rule": "X_piv in [3.8, 4.2] across BOTH centerline and xplanes at BOTH BR=1 and BR=2",
        "train_count": int(len(tr_df)),
        "test_count": int(len(te_df)),
        "train_by_br_kind": tr_df.groupby(["BR", "source_kind"]).size().to_dict() if False else {
            f"BR={int(b)}_{k}": int(v) for (b, k), v in tr_df.groupby(["BR", "source_kind"]).size().items()
        },
        "test_by_br_kind": {
            f"BR={int(b)}_{k}": int(v) for (b, k), v in te_df.groupby(["BR", "source_kind"]).size().items()
        },
        "duplicate_coords_across_split": int(dup_overlap),
        "wire_offsets_applied_D": VERIFIED_WIRE_OFFSETS_D,
        "velocity_checkpoint_unchanged": True,
    }
    (OUT_DIR / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    (OUT_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (OUT_DIR / "config.json").write_text(json.dumps({
        "model_config": th_model.model_config,
        "loss_weights": {"data": W_DATA, "energy_pde": W_PDE},
        "epochs": n_epochs, "lr": 3e-3, "seed": SEED, "elapsed_s": round(elapsed_s, 2),
        "collocation_bounds": {"min": col_min.tolist(), "max": col_max.tolist()},
    }, indent=2), encoding="utf-8")
    (OUT_DIR / "physics_residual_report.json").write_text(json.dumps(pde_report, indent=2), encoding="utf-8")
    (OUT_DIR / "validation_metrics.json").write_text(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "held_out_metrics": eval_by_br,
        "physics_residual_report": pde_report,
        "split_manifest": split_manifest,
    }, indent=2), encoding="utf-8")

    print("\n=== HELD-OUT EXPERIMENTAL THETA METRICS (X/D in [3.8, 4.2]) ===")
    for br_k, md in eval_by_br.items():
        print(f"\n[{br_k}]")
        for mname, m in md.items():
            print(f"  {mname:22s}: n={m['n']:3d} | MAE={m['mae']:.4f} | RMSE={m['rmse']:.4f} | R2={m['r2']:+.4f} | Bias={m['bias']:+.4f} | P95={m['p95_abs_err']:.4f}")
    print("\n=== HELD-OUT ENERGY PDE RESIDUAL ===")
    print(json.dumps(pde_report, indent=2))
    print(f"\nTraining time: {elapsed_s:.1f}s | Thermal params: {th_model.parameter_count():,} | Saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
