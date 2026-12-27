# AeroTwin Week 4 — Scientific Validation Report

> **Scientific Scope Statement:** Every model evaluated in this report predicts **steady-state adiabatic gas-phase CFD surface `StaticTemperature[K]`** from NASA `EEE-HPT-2_Stage.zip` (`sol_time = 0.0`, `WallTemperature[K] = 0.0`). These benchmarks do **not** validate solid-blade internal temperature, transient heating, conjugate heat transfer (CHT), or thermoelastic stress.

---

## 1. Benchmark Execution & Integrity Verification

All metrics were produced by the standalone read-only script [run_unified_benchmark.py](file:///D:/agy/AeroTwin/validation/run_unified_benchmark.py) on CPU (`torch 2.1.2+cpu`, Python `3.11.7`). No existing checkpoints, training notebooks, backend files, frontend files, or previously saved results were modified.

**Generated outputs:**
- Summary JSON (with SHA-256 dataset/checkpoint fingerprints & environment metadata): [unified_benchmark_summary.json](file:///D:/agy/AeroTwin/results/validation/unified_benchmark_summary.json)
- Summary CSV: [unified_benchmark_summary.csv](file:///D:/agy/AeroTwin/results/validation/unified_benchmark_summary.csv)
- Aligned per-coordinate predictions CSV (`18,162` rows): [unified_benchmark_predictions.csv](file:///D:/agy/AeroTwin/results/validation/unified_benchmark_predictions.csv)

**Hard integrity assertions — all PASSED:**
- Dataset uniqueness: `20,992` unique `(blade_row_id, X, Y, Z)` rows (`5,248` per blade row).
- `ThermalPINN v2` checkpoint/weights equality: `max |ckpt - weights.pt| = 0.0`; `scaler_params` match metadata and reconstructed training set (`max diff < 1e-12`).
- **Phase 9 registry reproduction:** `max |ΔMAE| = 0.000e+00 K`, `max |ΔRMSE| = 0.000e+00 K`, `max |ΔR²| = 0.000e+00`.
- **Phase 7 per-row MLP verification** (`SurfaceMLP3D`, `3 -> 64×4 SiLU -> 1`, `12,801` params, `RowScaler3D`, verified via stored `best_val_loss` without retraining):
  - `Benchmark A / Stator_1`: `|Δval_loss| = 2.812e-09` (`best_epoch = 340`) — **Verified**
  - `Benchmark A / Rotor_1`: `|Δval_loss| = 1.123e-08` (`best_epoch = 1`) — **Verified** *(early-stopping collapse)*
  - `Benchmark A / Stator_2`: `|Δval_loss| = 1.023e-07` (`best_epoch = 80`) — **Verified**
  - `Benchmark A / Rotor_2`: `|Δval_loss| = 1.362e-08` (`best_epoch = 20`) — **Verified**
  - `Benchmark B / Rotor_1`: `|Δval_loss| = 7.543e-09` (`best_epoch = 60`) — **Verified**
- **Exact spatial split separation & overlap audit:**

| Split | Test Nodes | In `PINN_v2_train` | In `PINN_v2_holdout` | Phase 9 Min Train→Test Dist | `PINN v2` Min Train→Test Dist |
|---|---:|---:|---:|---:|---:|
| **Benchmark A (Interpolation, `block=4`, `4.0 mm` buffer)** | `2,100` (`525`/row) | **`0`** | **`2,100`** | `4.001–4.152 mm` | `0.536–0.953 mm` |
| **Benchmark B (Extrapolation, `x ≥ q82`, `3.5 mm` buffer)** | `3,780` (`945`/row) | **`3,046` (80.6%)** | **`734` (19.4%)** | `9.945–12.699 mm` | `0.000 mm` |

> **Buffer Asymmetry Note (Track 1):** `ThermalPINN v2` is strictly leakage-free on Benchmark A (`0` exact node overlaps with `PINN_v2_train`), though its original training split excluded the middle 20% `z_m` band (`z_q40..z_q60`) without an explicit `4.0 mm` buffer on the low-`z` edge (so `PINN v2` actually has *closer* training neighbors at `0.54–0.95 mm` than Phase 9's `4.00–4.15 mm`).

---

## 2. Track 1 — Spatial Interpolation (Benchmark A, `N = 2,100`, `525`/row)

Every model below was evaluated on the **exact same `525` held-out coordinates per blade row**. Signed bias convention: `Mean Bias = mean(Pred - Actual)`.

| Blade Row | Model | MAE [K] | RMSE [K] | R² | Mean Bias [K] | P95 \|Err\| [K] |
|---|---|---:|---:|---:|---:|---:|
| `Stator_1` | **`Phase9_5NN`** | **0.7373** | **1.7435** | **+0.8237** | -0.3858 | **3.2249** |
| `Stator_1` | `Phase7_PerRow_MLP` | 1.2891 | 2.2652 | +0.7025 | -0.2780 | 6.0665 |
| `Stator_1` | `Row_Mean_Baseline` | 3.9166 | 4.5169 | -0.1830 | +1.7767 | 7.5915 |
| `Stator_1` | `ThermalPINN_v2` | 14.9369 | 18.0511 | **-17.8940** | -5.2039 | 37.6141 |
| `Rotor_1` | **`Phase9_10NN`** | **2.9521** | **3.9523** | **+0.5003** | +1.3786 | **8.2122** |
| `Rotor_1` | `Phase7_PerRow_MLP` *(epoch 1)* | 14.9428 | 15.9558 | -7.1444 | +14.9428 | 25.5759 |
| `Rotor_1` | `Row_Mean_Baseline` | 15.5951 | 16.5670 | -7.7803 | +15.5951 | 26.2190 |
| `Rotor_1` | `ThermalPINN_v2` | 18.0654 | 24.4841 | **-18.1774** | +15.8609 | 52.7740 |
| `Stator_2` | **`Phase9_10NN`** | **2.0088** | **2.7344** | **+0.6377** | -0.7736 | **5.4648** |
| `Stator_2` | `Phase7_PerRow_MLP` | 3.1112 | 3.8941 | +0.2652 | -0.9009 | 7.8490 |
| `Stator_2` | `Row_Mean_Baseline` | 6.2428 | 7.4665 | -1.7015 | -5.9255 | 13.7722 |
| `Stator_2` | `ThermalPINN_v2` | 16.9939 | 25.2694 | **-29.9432** | -11.6542 | 54.7126 |
| `Rotor_2` | **`Phase9_5NN`** | **2.2966** | **3.1096** | **+0.7108** | -0.2626 | **6.4746** |
| `Rotor_2` | `Phase7_PerRow_MLP` | 7.1787 | 9.0576 | -1.4539 | +1.3346 | 18.9549 |
| `Rotor_2` | `Row_Mean_Baseline` | 17.3097 | 18.2498 | -8.9623 | +17.3097 | 27.8492 |
| `Rotor_2` | `ThermalPINN_v2` | 10.3624 | 12.6616 | **-3.7953** | +7.5286 | 25.4984 |

**Key takeaway:** On identical, leakage-free interpolation coordinates, **Phase 9 per-row KNN wins all 4 blade rows** by a wide margin (`0.74–2.95 K` MAE, positive R² `0.50–0.82`). `ThermalPINN_v2` is worse than both Phase 9 KNN and the constant `Row_Mean_Baseline` on `Stator_1`, `Rotor_1`, and `Stator_2`, and worse than `Phase9_5NN` and `Phase7_PerRow_MLP` on all 4 rows. Notice also that `Row_Mean_Baseline` itself has negative R² on `Rotor_1`/`Rotor_2` here because the interior spanwise decile (`block=4`) has a mean temperature shifted by `15.6–17.3 K` relative to the rest of the blade row.

---

## 3. Track 2A — Full Axial Extrapolation (Benchmark B, `N = 3,780`, `945`/row)

> **Exclusion Notice:** `ThermalPINN_v2` is **excluded** from Track 2A because `3,046 / 3,780` (**80.6%**) of Benchmark B test coordinates were inside `ThermalPINN_v2`'s training set. Reporting it here would constitute severe data leakage.

| Blade Row | Model | MAE [K] | RMSE [K] | R² | Mean Bias [K] | P95 \|Err\| [K] |
|---|---|---:|---:|---:|---:|---:|
| `Stator_1` | **`Phase9_10NN`** | **2.9101** | **3.5870** | **+0.0199** | +0.4873 | **7.4971** |
| `Stator_1` | `Row_Mean_Baseline` | 2.9584 | 3.8848 | -0.1496 | +1.4013 | 8.5962 |
| `Rotor_1` | **`Phase9_Independent_MLP`** | **4.9286** | **6.4763** | **+0.4860** | -0.0726 | **14.0598** |
| `Rotor_1` | `Row_Mean_Baseline` | 8.4149 | 10.1736 | -0.2684 | +4.6797 | 20.1462 |
| `Stator_2` | **`Phase9_5NN`** | **3.6371** | 5.0235 | -0.3452 | +3.1467 | 11.5411 |
| `Stator_2` | `Row_Mean_Baseline` | 4.1404 | **4.8918** | **-0.2755** | +2.2736 | **8.9602** |
| `Rotor_2` | **`Phase9_10NN`** | **3.9714** | **4.8798** | **+0.8212** | +0.1211 | **10.1743** |
| `Rotor_2` | `Row_Mean_Baseline` | 16.7780 | 18.9252 | -1.6890 | +14.9989 | 31.9451 |

---

## 4. Track 2B — Diagnostic Intersection Only (`BmB_test ∩ PINN_v2_holdout`, `N = 734`)

> **Diagnostic Label:** This subset is **NOT pure axial extrapolation** for `ThermalPINN_v2` (these `163–200` nodes/row were held out *spanwise* in `z_m` from `PINN_v2_train`, while axially adjacent `z` strips were seen during training). It is included strictly as a leakage-free diagnostic on shared coordinates.

| Blade Row | `n` | Model | MAE [K] | RMSE [K] | R² | Mean Bias [K] | P95 \|Err\| [K] |
|---|---:|---|---:|---:|---:|---:|---:|
| `Stator_1` | 163 | `Phase9_10NN` | **3.0955** | **3.2957** | **-0.0733** | +0.8382 | **4.6099** |
| `Stator_1` | 163 | `Row_Mean_Baseline` | 3.1855 | 3.6260 | -0.2992 | +1.7402 | 5.6702 |
| `Stator_1` | 163 | `ThermalPINN_v2` | 33.5193 | 33.9009 | **-112.5658** | -33.5193 | 39.4809 |
| `Rotor_1` | 174 | `Phase9_Independent_MLP` | **4.3648** | **5.5531** | **-0.2251** | -2.6432 | **11.9281** |
| `Rotor_1` | 174 | `ThermalPINN_v2` | 4.7712 | 5.9840 | -0.4227 | -2.4203 | 13.0849 |
| `Rotor_1` | 174 | `Row_Mean_Baseline` | 9.8969 | 10.9685 | -3.7798 | +9.7539 | 17.0824 |
| `Stator_2` | 200 | `Phase9_5NN` | **2.9944** | **3.8105** | **+0.0817** | +1.3986 | **7.5439** |
| `Stator_2` | 200 | `Row_Mean_Baseline` | 3.8166 | 4.5163 | -0.2900 | -2.1414 | 8.5822 |
| `Stator_2` | 200 | `ThermalPINN_v2` | 50.4902 | 50.7903 | **-162.1544** | -50.4902 | 58.0990 |
| `Rotor_2` | 197 | `Phase9_10NN` | **4.6621** | **5.0417** | **-4.4486** | +4.6621 | **7.3535** |
| `Rotor_2` | 197 | `ThermalPINN_v2` | 9.6777 | 10.3132 | -21.7991 | +9.6777 | 16.1903 |
| `Rotor_2` | 197 | `Row_Mean_Baseline` | 12.4999 | 12.6851 | -33.4920 | +12.4999 | 15.6345 |

---

## 5. Why `ThermalPINN v2` Has Negative Per-Row R² (Root-Cause Analysis)

### A. Law of Total Variance Decomposition (Track 1, `N = 2,100`)
- **Between-row variance:** **`99.877%`** of `SST_total` (driven by the `~422 K` inter-stage axial drop across the 4 blade rows).
- **Within-row variance:** **`0.123%`** of `SST_total`.

| Model | Global R² | Pooled Within-Row R² |
|---|---:|---:|
| **`Phase9_KNN`** | **0.999569** | **+0.6509** |
| `Phase7_PerRow_MLP` | 0.995703 | -2.4797 |
| `Row_Mean_Baseline` | 0.991770 | -5.6653 |
| `ThermalPINN_v2` | 0.979243 | **-15.8093** |

Global R² is dominated by the inter-stage step and must **never** be cited alone as evidence of local accuracy.

### B. Bias vs. Error-Variance MSE Decomposition (`ThermalPINN_v2`, Track 1)

| Blade Row | MSE [K²] | Bias² [K²] (% MSE) | Error Var [K²] (% MSE) | True Var [K²] | `std(pred)/std(true)` | Pearson `r` | Per-Row R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Stator_1` | 325.84 | 27.08 (8.3%) | **298.76 (91.7%)** | 17.25 | **4.70×** | 0.612 | -17.8940 |
| `Rotor_1` | 599.47 | 251.57 (42.0%) | **347.90 (58.0%)** | 31.26 | **3.76×** | 0.534 | -18.1774 |
| `Stator_2` | 638.54 | 135.82 (21.3%) | **502.72 (78.7%)** | 20.64 | **5.25×** | 0.402 | -29.9432 |
| `Rotor_2` | 160.32 | 56.68 (35.4%) | **103.64 (64.6%)** | 33.43 | **2.44×** | 0.787 | -3.7953 |

**Root Cause Conclusion:**
1. The negative per-row R² values are **real model errors**, not metric bugs or coordinate misalignment.
2. `ThermalPINN_v2` captures non-trivial intra-row rank correlation (`r = 0.40–0.79`), **but** its single global cross-row architecture + min-max normalization produces **2.44× to 5.25× over-dispersed predictions** inside each blade row (`58%–92%` of total MSE is error variance, not just row bias!) alongside opposing row-level offsets (`Rotor_1: +15.86 K`, `Stator_2: -11.65 K`).
3. Comparing `Phase7_PerRow_MLP` against `ThermalPINN_v2` isolates the effect of **global cross-row coupling vs. per-row modeling**: decoupling the rows immediately cuts MAE from `14.94 K → 1.29 K` on `Stator_1` and `16.99 K → 3.11 K` on `Stator_2`.
4. The metric is consistent with our previous Milestone 3 finding and explains why `ThermalPINN_v2` must remain labeled **experimental / poor local accuracy** in the dashboard and API.

---

## 6. Next Scientific Priorities

- Do **not** replace Phase 9 per-row models with `ThermalPINN_v2` for local surface temperature queries.
- Address per-row modeling and early stopping (specifically `Rotor_1`'s epoch-1 collapse) only in a separate, versioned experiment — never overwriting existing checkpoints.
- Treat volumetric solid-blade heat conduction, CHT, and thermoelastic stress as separate milestones requiring verified volumetric meshes, alloy properties, and non-adiabatic boundary conditions.
