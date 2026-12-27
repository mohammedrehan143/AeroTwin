"""AeroTwin Stage 2 — BR-Conditioned Multi-Regime 3D PINN Experiment.

Trains BRConditionedFourierPINN3D on NASA 3-hole film-cooling PIV BR=1 + BR=2
with STRICT spatial 4-plane holdouts (X/D in [2.669, 3.003, 3.336, 3.669]) at
EACH blowing ratio (40,320 held-out voxels per BR = 80,640 total).

Preserves all existing BR=1 and cross-BR checkpoints untouched (verified via SHA-256).
Saves all outputs strictly under: results/fluid_thermal_pinn/br_conditioned/
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.br_conditioned_pinn import (  # noqa: E402
    BRConditionedFourierPINN3D,
    continuity_3d_residual_br,
)

PIV_ZIP = ROOT / "PIV_data.zip"
ORIG_BR1_CKPT = ROOT / "results" / "fluid_thermal_pinn" / "piv_3d_br1" / "piv_3d_br1_fourier_pinn_v2.pt"
ORIG_CROSS_CKPT = ROOT / "results" / "fluid_thermal_pinn" / "cross_br_generalization" / "cross_br_fourier_pinn_br1_only.pt"
OUT_DIR = ROOT / "results" / "fluid_thermal_pinn" / "br_conditioned"
PLOT_DIR = OUT_DIR / "plots"

SEED = 42


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_piv_array(member: str) -> np.ndarray:
    with zipfile.ZipFile(PIV_ZIP, "r") as zf:
        with zf.open(member) as f:
            _hdr = f.readline()
            return np.loadtxt(f, dtype=np.float32)


def load_legacy_noncond_pinn(ckpt_path: Path) -> nn.Module:
    """Strictly load preserved non-conditioned BR=1 FourierFilmCooling3DPINN."""
    ck = torch.load(str(ckpt_path), map_location="cpu")
    cfg = ck["model_config"]

    class _LegacyFourier3D(nn.Module):
        def __init__(self):
            super().__init__()
            c_min = torch.tensor(cfg["c_min"], dtype=torch.float32)
            c_max = torch.tensor(cfg["c_max"], dtype=torch.float32)
            self.register_buffer("c_min", c_min)
            self.register_buffer("c_span", c_max - c_min)
            self.register_buffer("m_uvw", torch.tensor(cfg["mean_uvw"], dtype=torch.float32))
            self.register_buffer("s_uvw", torch.tensor(cfg["std_uvw"], dtype=torch.float32))
            g = torch.Generator().manual_seed(SEED)
            self.register_buffer("B", torch.randn(3, cfg["n_freqs"], generator=g) * cfg["freq_scale"])
            layers: list[nn.Module] = [nn.Linear(3 + 2 * cfg["n_freqs"], cfg["hidden_dim"]), nn.SiLU()]
            for _ in range(cfg["num_layers"] - 1):
                layers.extend([nn.Linear(cfg["hidden_dim"], cfg["hidden_dim"]), nn.SiLU()])
            layers.append(nn.Linear(cfg["hidden_dim"], 4))
            self.net = nn.Sequential(*layers)

        def forward(self, xyz_in):
            xn = 2.0 * (xyz_in - self.c_min) / self.c_span - 1.0
            proj = xn @ self.B
            raw = self.net(torch.cat([xn, torch.sin(proj), torch.cos(proj)], dim=-1))
            return (
                raw[:, 0] * self.s_uvw[0] + self.m_uvw[0],
                raw[:, 1] * self.s_uvw[1] + self.m_uvw[1],
                raw[:, 2] * self.s_uvw[2] + self.m_uvw[2],
            )

    net = _LegacyFourier3D()
    net.load_state_dict(ck["model_state_dict"], strict=True)
    net.eval()
    return net


def metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    err = yp - yt
    sst = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - np.sum(err ** 2) / sst) if sst > 0 else float("nan"),
        "bias": float(np.mean(err)),
        "p95_abs_err": float(np.percentile(np.abs(err), 95)),
    }


def matched_fd_divergence_on_held_planes(arr: np.ndarray, te_x_min: float = 2.5, te_x_max: float = 3.8):
    """Return exact (coords, |div_fd|) on interior stencils belonging to the held-out X/D planes."""
    g = arr.reshape(25, 72, 140, 22)
    gX, gY, gZ = g[:, :, :, 0], g[:, :, :, 1], g[:, :, :, 2]
    gU, gV, gW = g[:, :, :, 3], g[:, :, :, 4], g[:, :, :, 5]
    ok = g[:, :, :, 19] > 0

    dUdX = (gU[2:, 1:-1, 1:-1] - gU[:-2, 1:-1, 1:-1]) / (gX[2:, 1:-1, 1:-1] - gX[:-2, 1:-1, 1:-1])
    dVdY = (gV[1:-1, 2:, 1:-1] - gV[1:-1, :-2, 1:-1]) / (gY[1:-1, 2:, 1:-1] - gY[1:-1, :-2, 1:-1])
    dWdZ = (gW[1:-1, 1:-1, 2:] - gW[1:-1, 1:-1, :-2]) / (gZ[1:-1, 1:-1, 2:] - gZ[1:-1, 1:-1, :-2])

    cx, cy, cz = gX[1:-1, 1:-1, 1:-1], gY[1:-1, 1:-1, 1:-1], gZ[1:-1, 1:-1, 1:-1]
    in_ho = (cx >= te_x_min) & (cx <= te_x_max)
    m = (
        in_ho & ok[1:-1, 1:-1, 1:-1] & ok[2:, 1:-1, 1:-1] & ok[:-2, 1:-1, 1:-1]
        & ok[1:-1, 2:, 1:-1] & ok[1:-1, :-2, 1:-1]
        & ok[1:-1, 1:-1, 2:] & ok[1:-1, 1:-1, :-2]
    )
    coords = np.column_stack([cx[m], cy[m], cz[m]]).astype(np.float64)
    div_abs = np.abs(dUdX[m] + dVdY[m] + dWdZ[m]).astype(np.float64)
    return coords, div_abs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    sha_br1_before = sha256_file(ORIG_BR1_CKPT)
    sha_cross_before = sha256_file(ORIG_CROSS_CKPT)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Load verified NASA 3D PIV datasets (same exact grid!)
    a1 = load_piv_array("PIV 3hole BR=1_Blk - Fig A5 - website.dat")
    a2 = load_piv_array("PIV 3hole BR=2_Blk - Fig A5 - website.dat")
    assert a1.shape == (252000, 22) and a2.shape == (252000, 22)
    assert float(np.max(np.abs(a1[:, :3] - a2[:, :3]))) == 0.0

    xyz1, uvw1 = a1[:, :3].astype(np.float64), a1[:, 3:6].astype(np.float64)
    xyz2, uvw2 = a2[:, :3].astype(np.float64), a2[:, 3:6].astype(np.float64)

    # Strict leakage-free spatial holdout: 4 complete interior cross-planes at EACH BR
    ho1 = (xyz1[:, 0] >= 2.5) & (xyz1[:, 0] <= 3.8)
    ho2 = (xyz2[:, 0] >= 2.5) & (xyz2[:, 0] <= 3.8)
    held_planes = np.sort(np.unique(np.round(xyz1[ho1, 0], 3)))

    tr_xyz = np.vstack([xyz1[~ho1], xyz2[~ho2]])
    tr_br = np.concatenate([np.full(int((~ho1).sum()), 1.0), np.full(int((~ho2).sum()), 2.0)])
    tr_uvw = np.vstack([uvw1[~ho1], uvw2[~ho2]])

    # Fit ALL scaling strictly on training data only
    xyz_min = tr_xyz.min(axis=0)
    xyz_max = tr_xyz.max(axis=0)
    u_mean = tr_uvw.mean(axis=0)
    u_std = tr_uvw.std(axis=0)

    t0 = time.perf_counter()
    model = BRConditionedFourierPINN3D(
        xyz_min=xyz_min,
        xyz_max=xyz_max,
        br_min=1.0,
        br_max=2.0,
        mean_uvw=u_mean,
        std_uvw=u_std,
        hidden_dim=128,
        num_layers=5,
        n_freqs=32,
        freq_scale=2.0,
        seed=SEED,
    )
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    n_epochs = 900
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

    tr_xyz_t = torch.tensor(tr_xyz, dtype=torch.float32)
    tr_br_t = torch.tensor(tr_br, dtype=torch.float32)
    tr_uvw_nt = torch.tensor((tr_uvw - u_mean) / u_std, dtype=torch.float32)

    jet_idx = np.where(tr_xyz[:, 1] <= 2.2)[0]
    all_idx = np.arange(len(tr_xyz))
    rng = np.random.default_rng(SEED)

    BATCH_DATA = 4096
    BATCH_COL = 512
    W_DATA, W_CONT = 1.0, 0.25

    history = []
    for ep in range(n_epochs):
        opt.zero_grad()
        idx = np.concatenate([
            rng.choice(jet_idx, size=BATCH_DATA // 2, replace=True),
            rng.choice(all_idx, size=BATCH_DATA // 2, replace=True),
        ])
        up, vp, wp = model(tr_xyz_t[idx], tr_br_t[idx])
        yb = tr_uvw_nt[idx]
        l_data = torch.mean(
            ((up - model.m_uvw[0]) / model.s_uvw[0] - yb[:, 0]) ** 2
            + ((vp - model.m_uvw[1]) / model.s_uvw[1] - yb[:, 1]) ** 2
            + ((wp - model.m_uvw[2]) / model.s_uvw[2] - yb[:, 2]) ** 2
        ) / 3.0

        # Collocation: 50% jet core, 50% full spatial box; randomly split BR=1 vs BR=2
        yc = np.concatenate([rng.uniform(xyz_min[1], 2.2, BATCH_COL // 2), rng.uniform(xyz_min[1], xyz_max[1], BATCH_COL // 2)])
        xc = np.column_stack([rng.uniform(xyz_min[0], xyz_max[0], BATCH_COL), yc, rng.uniform(xyz_min[2], xyz_max[2], BATCH_COL)])
        brc = rng.choice([1.0, 2.0], size=BATCH_COL)
        l_cont = torch.mean(
            continuity_3d_residual_br(
                model,
                torch.tensor(xc, dtype=torch.float32, requires_grad=True),
                torch.tensor(brc, dtype=torch.float32),
            ) ** 2
        )

        loss = W_DATA * l_data + W_CONT * l_cont
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if ep % 100 == 0 or ep == n_epochs - 1:
            row = {"epoch": ep, "total": float(loss.item()), "data_norm": float(l_data.item()), "cont3D": float(l_cont.item())}
            history.append(row)
            print(f"[BR-Cond] ep={ep:3d} | total={row['total']:.5f} | data_norm={row['data_norm']:.5f} | cont3D={row['cont3D']:.5f}")

    elapsed_s = time.perf_counter() - t0
    model.eval()

    ckpt_out = OUT_DIR / "br_conditioned_fourier_pinn_3d.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model.model_config,
        "weights": {"data": W_DATA, "continuity_3d": W_CONT},
        "seed": SEED,
        "held_out_planes_X_over_D": held_planes.tolist(),
        "provenance": "real_experimental_nasa_3d_piv_BR1_and_BR2",
    }, str(ckpt_out))

    # Load preserved non-conditioned BR=1 model for fair head-to-head comparison
    legacy_pinn = load_legacy_noncond_pinn(ORIG_BR1_CKPT)

    def pred_br_cond(coords: np.ndarray, br_val: float) -> np.ndarray:
        out = []
        with torch.no_grad():
            for s in range(0, len(coords), 8192):
                xb = torch.tensor(coords[s:s+8192], dtype=torch.float32)
                bb = torch.full((len(xb),), br_val, dtype=torch.float32)
                u, v, w = model(xb, bb)
                out.append(np.column_stack([u.numpy(), v.numpy(), w.numpy()]))
        return np.vstack(out)

    def pred_legacy(coords: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for s in range(0, len(coords), 8192):
                xb = torch.tensor(coords[s:s+8192], dtype=torch.float32)
                u, v, w = legacy_pinn(xb)
                out.append(np.column_stack([u.numpy(), v.numpy(), w.numpy()]))
        return np.vstack(out)

    # Fit 4D 5-NN baseline on [X/D, Y/D, Z/D, BR] training set only
    tr_4d = np.column_stack([tr_xyz, tr_br])
    knn_models = [
        KNeighborsRegressor(n_neighbors=5, algorithm="kd_tree", n_jobs=-1).fit(tr_4d, tr_uvw[:, c])
        for c in range(3)
    ]

    def pred_knn(coords: np.ndarray, br_val: float) -> np.ndarray:
        q = np.column_stack([coords, np.full(len(coords), br_val)])
        return np.column_stack([knn_models[c].predict(q) for c in range(3)])

    names = ["U/Uinf", "V/Uinf", "W/Uinf"]
    eval_results: dict[str, dict] = {}
    regional_results: dict[str, dict] = {}
    div_comparison: dict[str, dict] = {}
    cached_preds: dict[str, dict[str, np.ndarray]] = {}

    for label, arr, te_mask, br_val in [
        ("BR1_held_out", a1, ho1, 1.0),
        ("BR2_held_out", a2, ho2, 2.0),
    ]:
        te_xyz = arr[te_mask, :3].astype(np.float64)
        te_uvw = arr[te_mask, 3:6].astype(np.float64)
        p_brc = pred_br_cond(te_xyz, br_val)
        p_leg = pred_legacy(te_xyz)
        p_knn = pred_knn(te_xyz, br_val)
        p_mean = np.tile(u_mean, (len(te_xyz), 1))
        cached_preds[label] = {"true": te_uvw, "brc": p_brc, "leg": p_leg, "xyz": te_xyz}

        eval_results[label] = {}
        jet_m = te_xyz[:, 1] <= 2.2
        free_m = ~jet_m
        regional_results[label] = {"jet_core_Y_le_2.2": {}, "freestream_Y_gt_2.2": {}}
        for c, nm in enumerate(names):
            eval_results[label][nm] = {
                "BR_Conditioned_PINN": metrics(te_uvw[:, c], p_brc[:, c]),
                "NonCond_PINN_BR1": metrics(te_uvw[:, c], p_leg[:, c]),
                "Baseline_5NN_4D": metrics(te_uvw[:, c], p_knn[:, c]),
                "Baseline_Mean": metrics(te_uvw[:, c], p_mean[:, c]),
            }
            regional_results[label]["jet_core_Y_le_2.2"][nm] = {
                "BR_Conditioned_PINN": metrics(te_uvw[jet_m, c], p_brc[jet_m, c]),
                "NonCond_PINN_BR1": metrics(te_uvw[jet_m, c], p_leg[jet_m, c]),
            }
            regional_results[label]["freestream_Y_gt_2.2"][nm] = {
                "BR_Conditioned_PINN": metrics(te_uvw[free_m, c], p_brc[free_m, c]),
                "NonCond_PINN_BR1": metrics(te_uvw[free_m, c], p_leg[free_m, c]),
            }

        # Consistent 3D divergence on EXACT same held-out interior stencil coordinates!
        st_coords, fd_div = matched_fd_divergence_on_held_planes(arr, 2.5, 3.8)
        sub = np.linspace(0, len(st_coords) - 1, min(4000, len(st_coords)), dtype=int)
        sc_t = torch.tensor(st_coords[sub], dtype=torch.float32, requires_grad=True)
        br_t = torch.full((len(sc_t),), br_val, dtype=torch.float32)
        pinn_div = continuity_3d_residual_br(model, sc_t, br_t).detach().abs().numpy()
        fd_sub = fd_div[sub]
        div_comparison[label] = {
            "n_matched_stencils": int(len(sub)),
            "experimental_fd": {
                "mean_abs": float(fd_sub.mean()),
                "median_abs": float(np.median(fd_sub)),
                "p95_abs": float(np.percentile(fd_sub, 95)),
            },
            "br_cond_pinn_autograd": {
                "mean_abs": float(pinn_div.mean()),
                "median_abs": float(np.median(pinn_div)),
                "p95_abs": float(np.percentile(pinn_div, 95)),
            },
        }

    # Phase 6: BR sensitivity probe (DOCUMENTED: intermediate BR=1.25/1.5/1.75 UNVALIDATED!)
    br_grid = [1.0, 1.25, 1.5, 1.75, 2.0]
    probe_pts = np.array([
        [3.003, 0.613, 0.0],   # jet core
        [3.003, 4.000, 0.0],   # outer freestream
    ], dtype=np.float64)
    sensitivity = {"jet_core_X3_Y0.61_Z0": [], "freestream_X3_Y4.0_Z0": []}
    with torch.no_grad():
        for bv in br_grid:
            u, v, w = model(torch.tensor(probe_pts, dtype=torch.float32), torch.full((2,), bv, dtype=torch.float32))
            sensitivity["jet_core_X3_Y0.61_Z0"].append({"BR": bv, "U": float(u[0]), "V": float(v[0]), "W": float(w[0])})
            sensitivity["freestream_X3_Y4.0_Z0"].append({"BR": bv, "U": float(u[1]), "V": float(v[1]), "W": float(w[1])})

    # Phase 7: Publication-quality 300 DPI plots
    # Plot 1: BR=2 held-out plane X/D=3.003 (True vs BR-Cond vs Non-Cond vs |Error|)
    xyz_b2 = cached_preds["BR2_held_out"]["xyz"]
    t_b2 = cached_preds["BR2_held_out"]["true"]
    p_b2 = cached_preds["BR2_held_out"]["brc"]
    l_b2 = cached_preds["BR2_held_out"]["leg"]
    pm = np.isclose(np.round(xyz_b2[:, 0], 3), 3.003) & (xyz_b2[:, 1] <= 3.0)
    yg = xyz_b2[pm, 1].reshape(-1, 140)
    zg = xyz_b2[pm, 2].reshape(-1, 140)

    fig, axes = plt.subplots(3, 3, figsize=(14, 9), sharex=True, sharey=True)
    for r, nm in enumerate(names):
        gt = t_b2[pm, r].reshape(-1, 140)
        pr = p_b2[pm, r].reshape(-1, 140)
        er = np.abs(pr - gt)
        vmin, vmax = float(min(gt.min(), pr.min())), float(max(gt.max(), pr.max()))
        i0 = axes[r, 0].pcolormesh(zg, yg, gt, shading="auto", cmap="turbo", vmin=vmin, vmax=vmax)
        i1 = axes[r, 1].pcolormesh(zg, yg, pr, shading="auto", cmap="turbo", vmin=vmin, vmax=vmax)
        i2 = axes[r, 2].pcolormesh(zg, yg, er, shading="auto", cmap="magma")
        axes[r, 0].set_ylabel(f"{nm}\nY/D")
        if r == 0:
            axes[r, 0].set_title("BR=2 Held-Out Actual (X/D=3.003)")
            axes[r, 1].set_title("BR-Conditioned PINN Pred")
            axes[r, 2].set_title("|Pred - Actual| Error")
        plt.colorbar(i0, ax=axes[r, 0], fraction=0.046)
        plt.colorbar(i1, ax=axes[r, 1], fraction=0.046)
        plt.colorbar(i2, ax=axes[r, 2], fraction=0.046)
    for ci in range(3):
        axes[2, ci].set_xlabel("Z/D (spanwise)")
    plt.suptitle("BR-Conditioned 3D PINN on Unseen BR=2 Cross-Plane (X/D = 3.003)", fontsize=13)
    plt.tight_layout()
    p_plot1 = PLOT_DIR / "br2_held_out_plane_x3p0.png"
    plt.savefig(str(p_plot1), dpi=300)
    plt.close(fig)

    # Plot 2: BR-Conditioned vs Non-Conditioned R^2 bar comparison on BR=1 & BR=2 held-out
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    x_pos = np.arange(3)
    w_bar = 0.26
    for idx_b, lbl in enumerate(["BR1_held_out", "BR2_held_out"]):
        r2_brc = [eval_results[lbl][nm]["BR_Conditioned_PINN"]["r2"] for nm in names]
        r2_leg = [eval_results[lbl][nm]["NonCond_PINN_BR1"]["r2"] for nm in names]
        r2_knn = [eval_results[lbl][nm]["Baseline_5NN_4D"]["r2"] for nm in names]
        axes[idx_b].bar(x_pos - w_bar, r2_brc, w_bar, label="BR-Conditioned PINN")
        axes[idx_b].bar(x_pos, r2_leg, w_bar, label="Non-Cond PINN (BR=1)")
        axes[idx_b].bar(x_pos + w_bar, r2_knn, w_bar, label="5-NN (4D)")
        axes[idx_b].set_xticks(x_pos)
        axes[idx_b].set_xticklabels(names)
        axes[idx_b].set_ylim(0, 1.05)
        axes[idx_b].set_title(lbl.replace("_", " "))
        axes[idx_b].set_ylabel("R²")
        axes[idx_b].grid(axis="y", alpha=0.3)
        axes[idx_b].legend(fontsize=8)
    plt.suptitle("Held-Out 3D Velocity R²: BR-Conditioned vs Non-Conditioned PINN vs 5-NN")
    plt.tight_layout()
    p_plot2 = PLOT_DIR / "br_cond_vs_noncond_r2.png"
    plt.savefig(str(p_plot2), dpi=300)
    plt.close(fig)

    # Plot 3: BR sensitivity curve (with explicit unvalidated intermediate caveat)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(br_grid, [r["U"] for r in sensitivity["jet_core_X3_Y0.61_Z0"]], "o-", label="Jet core U/Uinf (Y/D=0.61)")
    ax.plot(br_grid, [r["V"] for r in sensitivity["jet_core_X3_Y0.61_Z0"]], "s-", label="Jet core V/Uinf (Y/D=0.61)")
    ax.plot(br_grid, [r["U"] for r in sensitivity["freestream_X3_Y4.0_Z0"]], "^--", label="Freestream U/Uinf (Y/D=4.0)")
    ax.axvspan(1.05, 1.95, color="gray", alpha=0.12, label="Unvalidated intermediate BR")
    ax.set_xlabel("Blowing Ratio (BR)")
    ax.set_ylabel("Predicted Velocity / Uinf")
    ax.set_title("Operating-Condition BR Sensitivity (Intermediate BR Unvalidated)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    p_plot3 = PLOT_DIR / "br_sensitivity_probe.png"
    plt.savefig(str(p_plot3), dpi=300)
    plt.close(fig)

    # Verify preserved checkpoints are untouched
    assert sha256_file(ORIG_BR1_CKPT) == sha_br1_before
    assert sha256_file(ORIG_CROSS_CKPT) == sha_cross_before

    verdict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "BR-Conditioned Multi-Regime 3D Velocity PINN (BR=1 & BR=2)",
        "preserved_checkpoints_unchanged": True,
        "split": {
            "total_voxels_combined": 504000,
            "train_voxels_combined": int(len(tr_xyz)),
            "held_out_per_br": 40320,
            "held_out_planes_X_over_D": held_planes.tolist(),
        },
        "training_config": {
            "epochs": n_epochs, "batch_data": BATCH_DATA, "batch_collocation": BATCH_COL,
            "lr": 3e-3, "seed": SEED, "elapsed_s": round(elapsed_s, 2),
            "parameter_count": model.parameter_count(),
            "loss_weights": {"data": W_DATA, "continuity_3d": W_CONT},
        },
        "history": history,
        "held_out_metrics": eval_results,
        "regional_metrics": regional_results,
        "matched_3d_divergence": div_comparison,
        "br_sensitivity_probe": sensitivity,
        "limitations": [
            "Intermediate BR values (e.g., BR=1.5) are NOT experimentally validated without an independent intermediate-BR dataset.",
            "Velocity-only flat-plate 3-hole film-cooling rig — does NOT predict T, p, or rotating EEE-HPT turbine-blade flow.",
            "Continuity loss only — full Navier-Stokes momentum is NOT enforced in this BR-conditioned run.",
        ],
    }
    (OUT_DIR / "br_conditioned_metrics_and_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    (OUT_DIR / "br_conditioned_training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print("\n=== HELD-OUT METRICS SUMMARY ===")
    for lbl in ["BR1_held_out", "BR2_held_out"]:
        print(f"\n[{lbl}] (N=40,320 unseen voxels)")
        for nm in names:
            print(f"  {nm}:")
            for mname, m in eval_results[lbl][nm].items():
                print(f"    {mname:22s}: MAE={m['mae']:.4f} | RMSE={m['rmse']:.4f} | R2={m['r2']:+.4f} | Bias={m['bias']:+.4f} | P95={m['p95_abs_err']:.4f}")
    print("\n=== MATCHED 3D DIVERGENCE ===")
    print(json.dumps(div_comparison, indent=2))
    print("\n=== BR SENSITIVITY PROBE ===")
    for k, v in sensitivity.items():
        print(f"  {k}:", [(r["BR"], round(r["U"], 3), round(r["V"], 3)) for r in v])
    print(f"\nTraining time: {elapsed_s:.1f}s | Params: {model.parameter_count():,} | Preserved ckpts unchanged: True")


if __name__ == "__main__":
    main()
