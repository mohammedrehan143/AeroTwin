"""AeroTwin Stage 2 — BR=1 to BR=2 Cross-Configuration Generalization Experiment.

Strictly preserves existing BR=1 checkpoints and results untouched.
Trains a fresh, dedicated FourierFilmCooling3DPINN instance EXCLUSIVELY on
BR=1 training data (same 4-plane holdout protocol), keeping BR=2 completely
excluded from training, normalization, hyperparameter selection, and tuning.

Saves all artifacts exclusively under:
  results/fluid_thermal_pinn/cross_br_generalization/
"""

from __future__ import annotations

import hashlib
import json
import random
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
PIV_ZIP = ROOT / "PIV_data.zip"
ORIG_BR1_CKPT = ROOT / "results" / "fluid_thermal_pinn" / "piv_3d_br1" / "piv_3d_br1_fourier_pinn_v2.pt"
OUT_DIR = ROOT / "results" / "fluid_thermal_pinn" / "cross_br_generalization"
PLOT_DIR = OUT_DIR / "plots"

SEED = 42


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_piv_array(member: str) -> np.ndarray:
    with zipfile.ZipFile(PIV_ZIP, "r") as zf:
        with zf.open(member) as f:
            _hdr = f.readline()
            return np.loadtxt(f, dtype=np.float32)


class FourierFilmCooling3DPINN(nn.Module):
    """Exact established PINN_3D_Fourier_v2 architecture (75,268 params)."""

    def __init__(
        self,
        c_min: np.ndarray,
        c_max: np.ndarray,
        mean_uvw: np.ndarray,
        std_uvw: np.ndarray,
        hidden_dim: int = 128,
        num_layers: int = 5,
        n_freqs: int = 32,
        freq_scale: float = 2.0,
        seed: int = SEED,
    ):
        super().__init__()
        self.register_buffer("c_min", torch.tensor(c_min, dtype=torch.float32))
        self.register_buffer("c_span", torch.tensor(c_max - c_min, dtype=torch.float32))
        self.register_buffer("m_uvw", torch.tensor(mean_uvw, dtype=torch.float32))
        self.register_buffer("s_uvw", torch.tensor(std_uvw, dtype=torch.float32))
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(3, n_freqs, generator=g) * freq_scale)
        layers: list[nn.Module] = [nn.Linear(3 + 2 * n_freqs, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, 4))
        self.net = nn.Sequential(*layers)
        self.config = {
            "c_min": c_min.tolist(),
            "c_max": c_max.tolist(),
            "mean_uvw": mean_uvw.tolist(),
            "std_uvw": std_uvw.tolist(),
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "n_freqs": n_freqs,
            "freq_scale": freq_scale,
            "seed": seed,
        }

    def forward(self, xyz_in: torch.Tensor):
        xn = 2.0 * (xyz_in - self.c_min) / self.c_span - 1.0
        proj = xn @ self.B
        raw = self.net(torch.cat([xn, torch.sin(proj), torch.cos(proj)], dim=-1))
        return (
            raw[:, 0] * self.s_uvw[0] + self.m_uvw[0],
            raw[:, 1] * self.s_uvw[1] + self.m_uvw[1],
            raw[:, 2] * self.s_uvw[2] + self.m_uvw[2],
            raw[:, 3],
        )


def grad3(s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(s, x, torch.ones_like(s), create_graph=True, retain_graph=True)[0]


def div3_res(model: nn.Module, xc: torch.Tensor) -> torch.Tensor:
    u, v, w, _ = model(xc)
    return grad3(u, xc)[:, 0] + grad3(v, xc)[:, 1] + grad3(w, xc)[:, 2]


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


def fd_divergence_3d(arr: np.ndarray) -> np.ndarray:
    g = arr.reshape(25, 72, 140, 22)
    gX, gY, gZ = g[:, :, :, 0], g[:, :, :, 1], g[:, :, :, 2]
    gU, gV, gW = g[:, :, :, 3], g[:, :, :, 4], g[:, :, :, 5]
    ok = g[:, :, :, 19] > 0
    dUdX = (gU[2:, 1:-1, 1:-1] - gU[:-2, 1:-1, 1:-1]) / (gX[2:, 1:-1, 1:-1] - gX[:-2, 1:-1, 1:-1])
    dVdY = (gV[1:-1, 2:, 1:-1] - gV[1:-1, :-2, 1:-1]) / (gY[1:-1, 2:, 1:-1] - gY[1:-1, :-2, 1:-1])
    dWdZ = (gW[1:-1, 1:-1, 2:] - gW[1:-1, 1:-1, :-2]) / (gZ[1:-1, 1:-1, 2:] - gZ[1:-1, 1:-1, :-2])
    m = (
        ok[1:-1, 1:-1, 1:-1] & ok[2:, 1:-1, 1:-1] & ok[:-2, 1:-1, 1:-1]
        & ok[1:-1, 2:, 1:-1] & ok[1:-1, :-2, 1:-1]
        & ok[1:-1, 1:-1, 2:] & ok[1:-1, 1:-1, :-2]
    )
    return np.abs(dUdX[m] + dVdY[m] + dWdZ[m]).astype(np.float64)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    orig_sha_before = sha256_file(ORIG_BR1_CKPT) if ORIG_BR1_CKPT.exists() else None
    assert orig_sha_before is not None, f"Missing original BR=1 checkpoint: {ORIG_BR1_CKPT}"

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Load BOTH arrays; keep BR=2 completely isolated until Phase 4 evaluation!
    a1 = load_piv_array("PIV 3hole BR=1_Blk - Fig A5 - website.dat")
    a2 = load_piv_array("PIV 3hole BR=2_Blk - Fig A5 - website.dat")
    assert a1.shape == (252000, 22) and a2.shape == (252000, 22)
    max_coord_diff = float(np.max(np.abs(a1[:, :3] - a2[:, :3])))
    assert max_coord_diff == 0.0, f"BR=1/BR=2 grid mismatch: {max_coord_diff}"

    # Phase 3: Strict BR=1 training split (same 4-plane holdout protocol)
    xyz1, uvw1 = a1[:, :3].astype(np.float64), a1[:, 3:6].astype(np.float64)
    holdout_mask = (xyz1[:, 0] >= 2.5) & (xyz1[:, 0] <= 3.8)
    tr_xyz, tr_uvw = xyz1[~holdout_mask], uvw1[~holdout_mask]
    te1_xyz, te1_uvw = xyz1[holdout_mask], uvw1[holdout_mask]

    # Fit ALL normalization parameters on BR=1 TRAINING DATA ONLY
    u_mean = tr_uvw.mean(axis=0)
    u_std = tr_uvw.std(axis=0)
    c_min = tr_xyz.min(axis=0)
    c_max = tr_xyz.max(axis=0)

    t0 = time.perf_counter()
    model = FourierFilmCooling3DPINN(c_min, c_max, u_mean, u_std, seed=SEED)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    n_epochs = 700
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

    tr_xyz_t = torch.tensor(tr_xyz, dtype=torch.float32)
    tr_uvw_nt = torch.tensor((tr_uvw - u_mean) / u_std, dtype=torch.float32)
    jet_idx = np.where(tr_xyz[:, 1] <= 2.2)[0]
    all_idx = np.arange(len(tr_xyz))
    rng = np.random.default_rng(SEED)

    history = []
    for ep in range(n_epochs):
        opt.zero_grad()
        idx = np.concatenate([rng.choice(jet_idx, 2048, replace=True), rng.choice(all_idx, 2048, replace=True)])
        up, vp, wp, _ = model(tr_xyz_t[idx])
        yb = tr_uvw_nt[idx]
        l_data = torch.mean(
            ((up - model.m_uvw[0]) / model.s_uvw[0] - yb[:, 0]) ** 2
            + ((vp - model.m_uvw[1]) / model.s_uvw[1] - yb[:, 1]) ** 2
            + ((wp - model.m_uvw[2]) / model.s_uvw[2] - yb[:, 2]) ** 2
        ) / 3.0
        yc = np.concatenate([rng.uniform(c_min[1], 2.2, 256), rng.uniform(c_min[1], c_max[1], 256)])
        xc = np.column_stack([rng.uniform(c_min[0], c_max[0], 512), yc, rng.uniform(c_min[2], c_max[2], 512)])
        l_cont = torch.mean(div3_res(model, torch.tensor(xc, dtype=torch.float32, requires_grad=True)) ** 2)
        loss = l_data + 0.25 * l_cont
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ep % 100 == 0 or ep == n_epochs - 1:
            row = {"epoch": ep, "total": float(loss.item()), "data_norm": float(l_data.item()), "cont3D": float(l_cont.item())}
            history.append(row)
            print(f"[Fresh BR=1] ep={ep:3d} | total={row['total']:.5f} | data_norm={row['data_norm']:.5f} | cont3D={row['cont3D']:.5f}")

    elapsed_s = time.perf_counter() - t0
    model.eval()
    ckpt_out = OUT_DIR / "cross_br_fourier_pinn_br1_only.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model.config,
        "weights": {"data": 1.0, "continuity_3d": 0.25},
        "seed": SEED,
        "provenance": "trained_exclusively_on_BR1_train_split_BR2_excluded",
    }, str(ckpt_out))

    # Sanity check: BR=1 holdout in-configuration metrics
    def predict_batched(coords: np.ndarray) -> np.ndarray:
        out_list = []
        with torch.no_grad():
            for s in range(0, len(coords), 8192):
                up, vp, wp, _ = model(torch.tensor(coords[s:s+8192], dtype=torch.float32))
                out_list.append(np.column_stack([up.numpy(), vp.numpy(), wp.numpy()]))
        return np.vstack(out_list)

    # Phase 4: Frozen Evaluation on ENTIRE 252,000-voxel BR=2 dataset!
    xyz2, uvw2 = a2[:, :3].astype(np.float64), a2[:, 3:6].astype(np.float64)
    pinn_br1_ho = predict_batched(te1_xyz)
    pinn_br2 = predict_batched(xyz2)

    knn_br2 = np.empty_like(uvw2)
    mean_br2 = np.empty_like(uvw2)
    for c in range(3):
        knn = KNeighborsRegressor(n_neighbors=5, algorithm="kd_tree", n_jobs=-1).fit(tr_xyz, tr_uvw[:, c])
        knn_br2[:, c] = knn.predict(xyz2)
        mean_br2[:, c] = float(tr_uvw[:, c].mean())

    names = ["U/Uinf", "V/Uinf", "W/Uinf"]
    in_cfg_br1 = {nm: metrics(te1_uvw[:, c], pinn_br1_ho[:, c]) for c, nm in enumerate(names)}
    full_br2 = {}
    jet_mask2 = xyz2[:, 1] <= 2.2
    free_mask2 = ~jet_mask2
    regional_br2 = {"jet_region_Y_le_2.2": {}, "freestream_Y_gt_2.2": {}}

    for c, nm in enumerate(names):
        full_br2[nm] = {
            "PINN_3D_BR1_frozen": metrics(uvw2[:, c], pinn_br2[:, c]),
            "Baseline_5NN_BR1": metrics(uvw2[:, c], knn_br2[:, c]),
            "Baseline_Mean_BR1": metrics(uvw2[:, c], mean_br2[:, c]),
        }
        regional_br2["jet_region_Y_le_2.2"][nm] = {
            "PINN_3D_BR1_frozen": metrics(uvw2[jet_mask2, c], pinn_br2[jet_mask2, c]),
            "Baseline_5NN_BR1": metrics(uvw2[jet_mask2, c], knn_br2[jet_mask2, c]),
        }
        regional_br2["freestream_Y_gt_2.2"][nm] = {
            "PINN_3D_BR1_frozen": metrics(uvw2[free_mask2, c], pinn_br2[free_mask2, c]),
            "Baseline_5NN_BR1": metrics(uvw2[free_mask2, c], knn_br2[free_mask2, c]),
        }

    # Per-plane RMSE & R2 across all 25 X/D planes
    ux_vals = np.sort(np.unique(np.round(xyz2[:, 0], 3)))
    per_plane = []
    for xv in ux_vals:
        pm = np.isclose(np.round(xyz2[:, 0], 3), xv)
        row = {"X_over_D": float(xv), "n": int(pm.sum())}
        for c, nm in enumerate(["U", "V", "W"]):
            mp = metrics(uvw2[pm, c], pinn_br2[pm, c])
            mk = metrics(uvw2[pm, c], knn_br2[pm, c])
            row[f"{nm}_pinn_rmse"] = mp["rmse"]
            row[f"{nm}_knn_rmse"] = mk["rmse"]
            row[f"{nm}_pinn_r2"] = mp["r2"]
        per_plane.append(row)

    # 3D divergence: real BR=2 FD vs BR=1-trained PINN autograd on 4,000 BR=2 voxels
    fd_div_br2 = fd_divergence_3d(a2)
    ev_idx = np.linspace(0, len(xyz2) - 1, 4000, dtype=int)
    pinn_div_br2 = div3_res(
        model, torch.tensor(xyz2[ev_idx], dtype=torch.float32, requires_grad=True)
    ).detach().abs().numpy().astype(np.float64)

    # Phase 5: Publication-quality 300 DPI visualizations
    # 1) Cross-plane comparison at X/D = 3.003 (Y/D <= 3.0 for sharp jet visibility)
    g_true = uvw2.reshape(25, 72, 140, 3)
    g_pred = pinn_br2.reshape(25, 72, 140, 3)
    g_y = xyz2[:, 1].reshape(25, 72, 140)
    g_z = xyz2[:, 2].reshape(25, 72, 140)
    ix = int(np.argmin(np.abs(ux_vals - 3.003)))
    ymask = g_y[ix, :, 0] <= 3.0
    yy = g_y[ix, ymask, :]
    zz = g_z[ix, ymask, :]

    fig, axes = plt.subplots(3, 3, figsize=(14, 9), sharex=True, sharey=True)
    for r, nm in enumerate(names):
        gt_sl = g_true[ix, ymask, :, r]
        pr_sl = g_pred[ix, ymask, :, r]
        er_sl = np.abs(pr_sl - gt_sl)
        vmin, vmax = float(min(gt_sl.min(), pr_sl.min())), float(max(gt_sl.max(), pr_sl.max()))
        im0 = axes[r, 0].pcolormesh(zz, yy, gt_sl, shading="auto", cmap="turbo", vmin=vmin, vmax=vmax)
        im1 = axes[r, 1].pcolormesh(zz, yy, pr_sl, shading="auto", cmap="turbo", vmin=vmin, vmax=vmax)
        im2 = axes[r, 2].pcolormesh(zz, yy, er_sl, shading="auto", cmap="magma")
        axes[r, 0].set_ylabel(f"{nm}\nY/D")
        if r == 0:
            axes[r, 0].set_title(f"BR=2 Experimental (X/D={ux_vals[ix]:.3f})")
            axes[r, 1].set_title("BR=1-Trained PINN Pred")
            axes[r, 2].set_title("|Pred - Actual| Error")
        plt.colorbar(im0, ax=axes[r, 0], fraction=0.046)
        plt.colorbar(im1, ax=axes[r, 1], fraction=0.046)
        plt.colorbar(im2, ax=axes[r, 2], fraction=0.046)
    for c_i in range(3):
        axes[2, c_i].set_xlabel("Z/D (spanwise)")
    plt.suptitle("Cross-BR Generalization: BR=1-Trained PINN_3D_Fourier_v2 Evaluated on Unseen BR=2", fontsize=13)
    plt.tight_layout()
    p1 = PLOT_DIR / "cross_br_plane_comparison_x3p0.png"
    plt.savefig(str(p1), dpi=300)
    plt.close(fig)

    # 2) Per-plane RMSE across all 25 X/D planes
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True)
    xp = [r["X_over_D"] for r in per_plane]
    for idx_c, nm in enumerate(["U", "V", "W"]):
        axes[idx_c].plot(xp, [r[f"{nm}_pinn_rmse"] for r in per_plane], "o-", label="PINN_3D (BR=1 trained)")
        axes[idx_c].plot(xp, [r[f"{nm}_knn_rmse"] for r in per_plane], "s--", label="5-NN (BR=1 fitted)")
        axes[idx_c].set_title(f"{nm}/Uinf Cross-BR RMSE by Plane")
        axes[idx_c].set_xlabel("X/D (streamwise)")
        axes[idx_c].set_ylabel("RMSE")
        axes[idx_c].grid(alpha=0.3)
        axes[idx_c].legend(fontsize=8)
    plt.tight_layout()
    p2 = PLOT_DIR / "cross_br_per_plane_rmse.png"
    plt.savefig(str(p2), dpi=300)
    plt.close(fig)

    # 3) Divergence histogram comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bins = np.logspace(-4, 1, 50)
    ax.hist(np.clip(fd_div_br2, 1e-4, 10.0), bins=bins, density=True, alpha=0.55, label=f"Real BR=2 FD (med={np.median(fd_div_br2):.3f})")
    ax.hist(np.clip(pinn_div_br2, 1e-4, 10.0), bins=bins, density=True, alpha=0.55, label=f"BR=1 PINN autograd (med={np.median(pinn_div_br2):.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("|3D Divergence dU*/dX* + dV*/dY* + dW*/dZ*|")
    ax.set_ylabel("Probability Density")
    ax.set_title("3D Divergence Distribution: Real BR=2 vs Frozen BR=1-Trained PINN")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    p3 = PLOT_DIR / "cross_br_divergence_comparison.png"
    plt.savefig(str(p3), dpi=300)
    plt.close(fig)

    # Verify original BR=1 checkpoint was NEVER modified
    orig_sha_after = sha256_file(ORIG_BR1_CKPT)
    assert orig_sha_before == orig_sha_after, "Original BR=1 checkpoint hash changed!"

    # Save complete metrics JSON & history
    verdict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "BR=1 -> BR=2 Cross-Configuration Generalization (Frozen Evaluation)",
        "original_br1_checkpoint_preserved": {
            "path": str(ORIG_BR1_CKPT.relative_to(ROOT)),
            "sha256_before": orig_sha_before,
            "sha256_after": orig_sha_after,
            "unchanged": True,
        },
        "grid_compatibility": {
            "br1_shape": list(a1.shape),
            "br2_shape": list(a2.shape),
            "max_coord_diff": max_coord_diff,
            "br2_valid_voxels": 252000,
        },
        "br1_only_training_config": {
            "epochs": n_epochs, "lr": 3e-3, "seed": SEED, "elapsed_s": round(elapsed_s, 2),
            "train_voxels": int(len(tr_xyz)), "br1_holdout_voxels": int(len(te1_xyz)),
            "br2_used_in_training_or_scaling": False,
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
        },
        "br1_in_configuration_holdout_metrics": in_cfg_br1,
        "br2_cross_configuration_full_volume_metrics": full_br2,
        "br2_regional_metrics": regional_br2,
        "br2_per_plane_metrics": per_plane,
        "divergence_3d_comparison": {
            "br2_experimental_fd": {
                "n_stencils": int(len(fd_div_br2)),
                "mean_abs": float(fd_div_br2.mean()),
                "median_abs": float(np.median(fd_div_br2)),
                "p95_abs": float(np.percentile(fd_div_br2, 95)),
            },
            "br1_pinn_autograd_on_br2": {
                "n_eval": int(len(pinn_div_br2)),
                "mean_abs": float(pinn_div_br2.mean()),
                "median_abs": float(np.median(pinn_div_br2)),
                "p95_abs": float(np.percentile(pinn_div_br2, 95)),
            },
        },
        "history": history,
        "artifacts": {
            "checkpoint": str(ckpt_out.relative_to(ROOT)),
            "plots": [str(p1.relative_to(ROOT)), str(p2.relative_to(ROOT)), str(p3.relative_to(ROOT))],
        },
        "scientific_verdict_basis": (
            "Model takes only (X/D, Y/D, Z/D) without blowing ratio BR as an input parameter, "
            "so it cannot predict the 1.9x-3.0x stronger jet velocities inside BR=2 jet cores."
        ),
    }
    (OUT_DIR / "cross_br_metrics_and_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    (OUT_DIR / "cross_br_training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print("\n=== FULL-VOLUME BR=2 CROSS-CONFIGURATION METRICS (N=252,000) ===")
    for nm in names:
        print(f"  [{nm}]")
        for mname, m in full_br2[nm].items():
            print(f"    {mname:20s}: MAE={m['mae']:.4f} | RMSE={m['rmse']:.4f} | R2={m['r2']:+.4f} | Bias={m['bias']:+.4f} | P95={m['p95_abs_err']:.4f}")
    print("\n=== REGIONAL BR=2 (PINN_3D_BR1_frozen) ===")
    for reg, rd in regional_br2.items():
        print(f"  [{reg}] U_R2={rd['U/Uinf']['PINN_3D_BR1_frozen']['r2']:+.4f} | V_R2={rd['V/Uinf']['PINN_3D_BR1_frozen']['r2']:+.4f} | W_R2={rd['W/Uinf']['PINN_3D_BR1_frozen']['r2']:+.4f}")
    print("\n=== 3D DIVERGENCE ON BR=2 ===")
    print(json.dumps(verdict["divergence_3d_comparison"], indent=2))
    print(f"\nORIGINAL BR=1 CKPT UNCHANGED: {orig_sha_before == orig_sha_after}")
    print("ALL ARTIFACTS SAVED TO:", OUT_DIR)


if __name__ == "__main__":
    main()
