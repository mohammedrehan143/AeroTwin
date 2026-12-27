# AeroTwin Stage 2 — Fluid and Thermal PINN (Updated with Full 3D NASA PIV Validation)

> **Overall Stage 2 Verdict: PARTIAL** *(Genuine 3D volumetric experimental velocity modelling with exact full 3D continuity **PASSED** on NASA `PIV_data.zip` `BR=1` (`25 × 72 × 140 = 252,000` voxels); coupled 2D centerline velocity+temperature **PASSED** on `u/Uinf, theta, rho_norm` in `Anemometry_data.zip`; **BLOCKED** for the rotating **NASA EEE-HPT 2-stage turbine blade** because no volumetric 3D CFD/experimental flow or solid mesh exists for that rotating geometry.)*

---

## 1. Completed Stage 2 Milestones

1. **Analytical PDE Engine (`src/physics/fluid_thermal.py` + `src/models/fluid_thermal_pinn.py`)**
   - Incompressible & compressible continuity, Navier–Stokes momentum (Stokes' hypothesis), energy, ideal-gas EOS, and adiabatic wall BC residual verified to `< 1e-10`–`< 1e-12` (`6/6` tests passing in `tests/test_stage2_fluid_thermal.py`).
2. **Real Experimental 2D Centerline Velocity + Thermal PINN (`BR=1`, `Anemometry_data.zip`)**
   - Trained & validated on `1,048` real hardware xT-probe measurements (`train = 768`, **untouched spatial holdout `test = 280`** in `x/D ∈ [3.5, 5.5]`).
   - Reproducible across Local CPU (`torch 2.1.2+cpu`) and Google Colab GPU (`torch 2.14.1+cu130`, `total_loss = 0.19657` vs `0.19638`).
   - Colab GPU held-out R²: `u/Uinf = +0.7351` (vs `5-NN +0.3652`), `theta = +0.9464` (vs `5-NN +0.8969`), `rho_norm = +0.8799` (vs `5-NN +0.8481`), `w/Uinf = +0.1791` (vs `5-NN +0.2229`).
   - Limitation: 2D symmetry-plane continuity omits unmeasured out-of-plane $\partial v^*/\partial y^*$.
3. **Real Experimental Full 3D Volumetric Velocity PINN (`BR=1`, `PIV_data.zip`)**
   - Deep audit verified `PIV 3hole BR=1_Blk - Fig A5 - website.dat` is a **100% valid (`NUM=101..400`), genuine 3D volumetric grid (`25 × 72 × 140 = 252,000` voxels)** with all 3 velocity components `(U/Uinf, V/Uinf, W/Uinf)`.
   - Enforces **exact full 3D continuity** $\frac{\partial U^*}{\partial X^*} + \frac{\partial V^*}{\partial Y^*} + \frac{\partial W^*}{\partial Z^*} = 0$ (**no omitted derivative**).
   - **Strict leakage-free spatial holdout:** `4` complete unseen interior cross-planes (`X/D ∈ [2.669, 3.003, 3.336, 3.669]`, **`N_train = 211,680`**, **`N_test = 40,320`**).

---

## 2. 3D NASA PIV Held-Out Results (`N = 40,320` Unseen Voxels, Exact Same Coordinates)

| Component | `v1` Raw Tanh (260 ep) | `Baseline_Mean` | `Baseline_5NN` | **`FourierFilmCooling3DPINN_v2`** | Winner |
|---|---:|---:|---:|---:|---|
| **`U/Uinf`** | `RMSE 0.1144` (`R² +0.3142`) | `0.1391` (`-0.0134`) | `0.0362` (`+0.9315`) | **`RMSE 0.0345` (`R² +0.9377`, `Bias +0.0017`, `P95 0.0687`)** | **`PINN_3D_v2`** |
| **`V/Uinf`** | `RMSE 0.0477` (`R² -0.0075`) | `0.0476` (`-0.0035`) | `0.0115` (`+0.9418`) | **`RMSE 0.0086` (`R² +0.9670`, `Bias -0.0007`, `P95 0.0161`)** | **`PINN_3D_v2`** |
| **`W/Uinf`** | `RMSE 0.0446` (`R² +0.1402`) | `0.0481` (`-0.0002`) | `0.0102` (`+0.9553`) | **`RMSE 0.0092` (`R² +0.9638`, `Bias -0.0003`, `P95 0.0192`)** | **`PINN_3D_v2`** |

### Why `v2` Dramatically Outperformed `v1`
1. **Target z-score normalization** eliminated the `9:1` variance imbalance (`std(U) = 0.135` vs `std(V, W) = 0.045`).
2. **3D Fourier features + `SiLU` (`75,268` params)** overcame `Tanh` spectral bias on compact jet cores.
3. **50/50 stratified training-only sampling** (`Y/D ≤ 2.2` jet core vs full training volume) prevented freestream collapse.

### Real 3D Divergence Comparison (No Omitted Derivative)
- **Experimental PIV finite-difference divergence** (`222,180` valid interior stencils): `mean |div_3d| = 0.0747`, **`median = 0.0132`**, `P95 = 0.4026`.
- **`FourierFilmCooling3DPINN_v2` held-out autograd divergence** (`4,000` unseen voxels): `mean |div_3d| = 0.0824`, **`median = 0.0153`**, `P95 = 0.4288`.

---

## 3. Critical Limitations & Axis-Swap Warning

- **Axis swap (`PIV` vs `Anemometry`):** `PIV` uses **`Y/D` = wall-normal, `Z/D` = spanwise**; `Anemometry` uses **`y/D` = spanwise, `z/D` = wall-normal**. Always permute axes explicitly before cross-dataset analysis.
- **Flat-plate ≠ rotating HPT:** Both `PIV` and `Anemometry` come from the **flat-plate 3-hole heated inclined jet film-cooling rig**, **not** the rotating 2-stage NASA EEE-HPT turbine blade.
- **Missing fields for full coupled 3D turbine Stage 2 → Stage 5:**
  - `PIV` contains **no temperature `T` or pressure `p`**.
  - Dimensional constants (`D, Uinf, Tinf, Tcool`) needed to convert normalized film-cooling results to SI.
  - Volumetric 3D CFD/experimental `(u, v, w, p, T, rho)` inside the rotating EEE-HPT passages.
  - Solid-blade tetrahedral mesh, alloy properties, non-adiabatic CHT BCs, and independent FEA stress reference.

---

## 4. Artifacts & Tests
- [src/models/film_cooling_3d_pinn.py](file:///D:/agy/AeroTwin/src/models/film_cooling_3d_pinn.py)
- [tests/test_stage2_3d_piv.py](file:///D:/agy/AeroTwin/tests/test_stage2_3d_piv.py) → **`3 passed in 5.80s`**
- [docs/DATASET_COMPATIBILITY_REPORT.md](file:///D:/agy/AeroTwin/docs/DATASET_COMPATIBILITY_REPORT.md)
- [notebooks/AeroTwin_Fluid_Thermal_PINN_Training.ipynb](file:///D:/agy/AeroTwin/notebooks/AeroTwin_Fluid_Thermal_PINN_Training.ipynb) (`26` cells, Sections 1–12, AST-verified)
- `results/fluid_thermal_pinn/piv_3d_br1/piv_3d_br1_verdict.json` (`v1`) & `piv_3d_br1_fourier_v2_verdict.json` (`v2`)
- `results/fluid_thermal_pinn/piv_3d_br1/piv_3d_br1_fourier_pinn_v2.pt`

---

## 5. BR=1 → BR=2 Cross-Configuration Generalization Verdict: **PARTIAL**

Run strictly via [validation/run_cross_br_experiment.py](file:///D:/agy/AeroTwin/validation/run_cross_br_experiment.py) (`BR=2` completely excluded from training, normalization, and tuning; original `BR=1` checkpoint SHA-256 verified **unchanged**: `29a868d5898ecc4a`).

### Grid Audit (`BR=1` vs `BR=2`)
- Both `(252,000, 22)`, `100%` valid (`BR=2 NUM=112..400`), **`max |BR1_xyz - BR2_xyz| = 0.0`**.
- **Physical regime shift (doubled blowing ratio):** `max U/Uinf` jumps `1.666 → 3.028` (`std 0.135 → 0.258`); `max V/Uinf` jumps `0.639 → 1.411` (`std 0.045 → 0.134`); `W/Uinf std 0.046 → 0.075`.

### Full-Volume `BR=2` Benchmark (`N = 252,000` Unseen Voxels)

| Component | Model (BR=1 Trained Only) | MAE | RMSE | R² | Bias | P95 \|Err\| |
|---|---|---:|---:|---:|---:|---:|
| **`U/Uinf`** | `PINN_3D_BR1_frozen` | 0.0830 | **0.2053** | **+0.3681** | -0.0689 | 0.4614 |
| `U/Uinf` | `Baseline_5NN_BR1` | **0.0794** | 0.2061 | +0.3634 | -0.0687 | **0.4602** |
| `U/Uinf` | `Baseline_Mean_BR1` | 0.1400 | 0.2681 | -0.0778 | -0.0720 | 0.6012 |
| **`V/Uinf`** | `PINN_3D_BR1_frozen` | 0.0439 | 0.0995 | +0.4517 | -0.0036 | 0.1967 |
| `V/Uinf` | `Baseline_5NN_BR1` | **0.0437** | **0.0994** | **+0.4533** | -0.0032 | **0.1945** |
| `V/Uinf` | `Baseline_Mean_BR1` | 0.0577 | 0.1344 | -0.0005 | -0.0030 | 0.2549 |
| **`W/Uinf`** | `PINN_3D_BR1_frozen` | 0.0284 | 0.0545 | +0.4771 | +0.0000 | 0.1261 |
| `W/Uinf` | `Baseline_5NN_BR1` | **0.0279** | **0.0543** | **+0.4805** | +0.0001 | **0.1240** |
| `W/Uinf` | `Baseline_Mean_BR1` | 0.0444 | 0.0753 | -0.0000 | +0.0000 | 0.1783 |

### Regional Breakdown & Divergence
- **Outer freestream (`Y/D > 2.2`):** **`U R² = +0.8581`**, **`W R² = +0.7013`** *(transfers well!)*; `V R² = -0.0481` *(near-zero variance)*.
- **Jet core (`Y/D ≤ 2.2`):** `U R² = +0.2592`, `V R² = +0.4452`, `W R² = +0.4155` *(unconditioned `(X, Y, Z)` model cannot know `BR` doubled — matches `5-NN` within `±0.001` RMSE)*.
- **3D divergence on `BR=2`:** Experimental FD `mean = 0.1570`, `median = 0.0254`, `P95 = 0.7923` vs frozen `BR=1` PINN autograd `mean = 0.0729`, `median = 0.0169`, `P95 = 0.3743`.
- **Saved artifacts:** `results/fluid_thermal_pinn/cross_br_generalization/` (checkpoint, JSON metrics, training history, 3× `300 DPI` PNG figures).

---

## 6. BR-Conditioned Multi-Regime 3D PINN Verdict: **PASS** *(BR=1 & BR=2 Velocity; Intermediate BR Unvalidated)*

Implemented separately in [src/models/br_conditioned_pinn.py](file:///D:/agy/AeroTwin/src/models/br_conditioned_pinn.py) (`75,267` params; spatial-only Fourier encoding on `(X/D, Y/D, Z/D)` + linear `BR` operating-condition input; exact 3D continuity holding `BR` fixed) and executed via [validation/run_br_conditioned_experiment.py](file:///D:/agy/AeroTwin/validation/run_br_conditioned_experiment.py). All prior `BR=1` & cross-BR checkpoints verified **unchanged** via SHA-256.

### Held-Out Multi-Regime Benchmark (`4` Unseen Planes per BR = `80,640` Voxels Total)

| Regime | Comp | `NonCond_PINN_BR1` | `Baseline_5NN_4D` | **`BR_Conditioned_PINN`** | Key Gain |
|---|---|---:|---:|---:|---|
| **`BR=1`** (`40,320`) | `U/Uinf` | `0.0345` (`+0.9377`) | `0.0362` (`+0.9315`) | **`0.0319` (`+0.9466`, `Bias -0.0007`)** | Beats both |
| **`BR=1`** (`40,320`) | `V/Uinf` | **`0.0086` (`+0.9670`)** | `0.0115` (`+0.9418`) | `0.0131` (`+0.9237`, `Bias -0.0013`) | Single-BR wins (`3×` smaller std) |
| **`BR=1`** (`40,320`) | `W/Uinf` | **`0.0092` (`+0.9638`)** | `0.0102` (`+0.9553`) | `0.0098` (`+0.9588`, `Bias -0.0006`) | Beats `5-NN` |
| **`BR=2`** (`40,320`) | `U/Uinf` | `0.2575` (`+0.2947`) | `0.1459` (`+0.7735`) | **`0.0405` (`+0.9826`, `Bias -0.0015`)** | **`3.6×` lower RMSE vs `5-NN`** |
| **`BR=2`** (`40,320`) | `V/Uinf` | `0.1309` (`+0.3704`) | `0.0553` (`+0.8878`) | **`0.0232` (`+0.9802`, `Bias -0.0027`)** | **`2.4×` lower RMSE vs `5-NN`** |
| **`BR=2`** (`40,320`) | `W/Uinf` | `0.0713` (`+0.4402`) | `0.0271` (`+0.9192`) | **`0.0179` (`+0.9646`, `Bias -0.0004`)** | **`1.5×` lower RMSE vs `5-NN`** |

*(Values formatted as `RMSE (R²)`.)*

### Matched-Stencil 3D Continuity (`4,000` Exact Held-Out Stencils per BR)
- **`BR=1`:** Experimental FD `mean = 0.0891, median = 0.0147, P95 = 0.4734` vs `BR_Conditioned_PINN` **`mean = 0.0724, median = 0.0150, P95 = 0.3703`** (`-19%` mean, `-22%` P95).
- **`BR=2`:** Experimental FD `mean = 0.2147, median = 0.0330, P95 = 1.0751` vs `BR_Conditioned_PINN` **`mean = 0.1769, median = 0.0335, P95 = 0.7973`** (`-18%` mean, `-26%` P95).

### BR Sensitivity & Explicit Limits
- Monotonic jet-core response (`X/D=3.003, Y/D=0.613, Z/D=0.0`): `U/Uinf: 1.428 → 1.986`, `V/Uinf: 0.272 → 0.722` across `BR = 1.0 → 2.0`; freestream (`Y/D=4.0`) invariant (`U: 0.930 → 0.948`).
- **Limits:** Intermediate `BR` values (e.g., `1.5`) are **NOT experimentally validated** by two-BR training alone; continuity loss only (not full Navier–Stokes momentum); flat-plate velocity only (no `T`, `p`, or rotating EEE-HPT blade).
- **Saved artifacts:** `results/fluid_thermal_pinn/br_conditioned/` (checkpoint, JSON metrics, history, 3× `300 DPI` PNG figures).

---

## 7. One-Way Coupled 3D Thermal Advection–Diffusion PINN Verdict: **PASS** *(Sparse Flat-Plate `theta`; Not Full CHT / Turbine Blade)*

Implemented in [src/models/thermal_advection_diffusion_pinn.py](file:///D:/agy/AeroTwin/src/models/thermal_advection_diffusion_pinn.py) (`33,122` params) and executed via [validation/run_one_way_thermal_pinn.py](file:///D:/agy/AeroTwin/validation/run_one_way_thermal_pinn.py):
- **Frozen velocity coupling:** Loaded `br_conditioned_fourier_pinn_3d.pt` (`requires_grad=False`, `.eval()`); all 3 velocity checkpoint SHA-256 hashes and every velocity weight tensor verified **bit-identical** after training.
- **Exact per-file wire offset & axis transform:** `(X_PIV, Y_PIV, Z_PIV)_thermal = (x, z_temp, +y)_Anem` with verified offsets **`+0.1333 D`** (`BR=1/2` centerline, `BR=2` xplanes) and **`+0.0500 D`** (`BR=1` xplanes).
- **Strict leakage-free split:** Held out **`X_PIV ∈ [3.8, 4.2]`** across BOTH `centerline` & `xplanes` at BOTH `BR=1` & `BR=2` (`train = 9,705`, `held_out_test = 1,290`, **`duplicate_overlap = 0`**; note `10,995` raw rows contain `7,528` unique `coord_uid`s due to `uv`/`uw` dual-pass zones within the same planes, with zero cross-split overlap).
- **Governing dimensionless steady equation:** $\mathbf{u}^*_{\text{PIV}} \cdot \nabla^*\theta_\phi - \frac{1}{\mathrm{Pe}_{\mathrm{eff}}}\nabla^{*2}\theta_\phi = 0$ *(learned effective turbulent closure `1/Pe_eff = 0.00929`, `Pe_eff ≈ 107.6`; not molecular diffusivity)*.

### Held-Out Experimental `theta` Benchmark (`X/D ∈ [3.8, 4.2]`, Exact Same Coordinates)

| Regime | Model | `n` | MAE | RMSE | R² | Bias | P95 \|Err\| |
|---|---|---:|---:|---:|---:|---:|---:|
| **`BR=1`** | **`Thermal_PINN_3D`** | `578` | **`0.0322`** | **`0.0541`** | **`+0.9403`** | **`+0.0105`** | **`0.1264`** |
| `BR=1` | `Baseline_IDW_Interp` | `578` | `0.0982` | `0.1634` | `+0.4561` | `+0.0500` | `0.3841` |
| `BR=1` | `Baseline_5NN_4D` | `578` | `0.1034` | `0.1684` | `+0.4224` | `+0.0519` | `0.4070` |
| **`BR=2`** | **`Thermal_PINN_3D`** | `712` | **`0.0391`** | **`0.0563`** | **`+0.9353`** | **`-0.0040`** | **`0.1243`** |
| `BR=2` | `Baseline_IDW_Interp` | `712` | `0.0910` | `0.1516` | `+0.5311` | `+0.0086` | `0.3597` |
| `BR=2` | `Baseline_5NN_4D` | `712` | `0.0930` | `0.1560` | `+0.5035` | `+0.0110` | `0.3782` |

- **`3.02×` (`BR=1`) & `2.69×` (`BR=2`) lower RMSE vs IDW interpolation** across the `2.0 D` streamwise gap.
- **Held-out energy residual (`N = 1,290` inside PIV box):** `mean = 0.0875`, **`median = 0.0343`**, `P95 = 0.3387`.
- **Saved artifacts:** `results/fluid_thermal_pinn/thermal_pinn_v1/` (checkpoint, config, history, split manifest, physics residual report, validation metrics, 2× `300 DPI` PNG figures).
- **Explicit limits:** Measured `theta` is sparse (`1` centerline + `5` cross-planes per BR); **not** full-volume 3D thermal validation, **not** CHT, **not** dimensional SI temperature (missing `T_inf, T_cool, D, U_inf`), and **not** rotating **EEE-HPT** turbine-blade validation.

---

## 8. Thermal PINN LOPO Spatial Robustness Validation Verdict: **PASS** *(Across `X/D = 3.0, 4.0, 6.0` & `BR = 1, 2`)*

Executed via [validation/run_thermal_robustness_lopo.py](file:///D:/agy/AeroTwin/validation/run_thermal_robustness_lopo.py) using **separate** leave-one-plane-out models for `X/D = 3.0` (`[2.8, 3.2]`) and `X/D = 6.0` (`[5.8, 6.2]`). All **4** prior checkpoints verified **SHA-256 unchanged** (`piv_3d_br1_fourier_pinn_v2.pt`, `cross_br_fourier_pinn_br1_only.pt`, `br_conditioned_fourier_pinn_3d.pt`, `thermal_adv_diff_pinn_v1.pt`).

| Held-Out Plane | BR | `n` | **`Thermal_PINN_3D`** (`RMSE / R²`) | `Baseline_IDW` (`RMSE / R²`) | `Baseline_5NN` (`RMSE`) | Gain vs `IDW` |
|---|---|---:|---:|---:|---:|---|
| **`X/D = 3.0`** *(LOPO)* | `BR=1` | `526` | **`0.0807` / `+0.9124`** | `0.2040` / `+0.4402` | `0.2235` | **`2.53×` lower** |
| **`X/D = 3.0`** *(LOPO)* | `BR=2` | `698` | **`0.0636` / `+0.9465`** | `0.2039` / `+0.4510` | `0.1929` | **`3.21×` lower** |
| **`X/D = 4.0`** *(v1 orig)* | `BR=1` | `578` | **`0.0541` / `+0.9403`** | `0.1634` / `+0.4561` | `0.1684` | **`3.02×` lower** |
| **`X/D = 4.0`** *(v1 orig)* | `BR=2` | `712` | **`0.0563` / `+0.9353`** | `0.1516` / `+0.5311` | `0.1560` | **`2.69×` lower** |
| **`X/D = 6.0`** *(LOPO)* | `BR=1` | `712` | **`0.0506` / `+0.9142`** | `0.2142` / **`-0.5385`** | `0.2226` | **`4.23×` lower** |
| **`X/D = 6.0`** *(LOPO)* | `BR=2` | `1,102` | **`0.0405` / `+0.9172`** | `0.1450` / **`-0.0633`** | `0.1405` | **`3.58×` lower** |

- **Stability of learned turbulent closure `Pe_eff`:** `111.1` (`X=3.0`), `107.6` (`X=4.0`), `114.3` (`X=6.0`) — consistent within `±3%` across 3 independent holdouts (still an effective turbulent parameter, **not** molecular diffusivity!).
- **Physical residual structure:** Residuals peak in the high-gradient jet core (`X=3.0, BR=2`: `0.2529` core vs `0.0142` outer; `X=3.0, BR=1`: `0.1038` core vs `0.0045` outer) and decay downstream by `X=6.0` (`0.0274` `BR=1`, `0.0556` `BR=2`).
- **Artifacts:** `results/fluid_thermal_pinn/thermal_robustness_v1/` (`thermal_robustness_verdict.json`, `lopo_rmse_comparison_x3_x4_x6.png`, `lopo_parity_x3_x6.png`, separate LOPO checkpoints).
