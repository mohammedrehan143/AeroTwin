# AeroTwin — Implementation & Validation Status (`IMPLEMENTATION_STATUS.md`)

> **Scientific Scope Distinction:** All models currently trained and recovered in AeroTwin predict **steady-state adiabatic gas-phase CFD surface `StaticTemperature[K]`** from NASA `EEE-HPT-2_Stage.zip` (`sol_time = 0.0`, `WallTemperature[K] = 0.0`). **Numerical checkpoint reproduction ≠ scientific solid-blade thermal validation.** AeroTwin is not yet a validated solid-blade thermal or thermoelastic stress digital twin.

---

## 1. Milestone Status Summary

| Milestone | Status | Notes |
|---|---|---|
| **M1 — Phase 0 Read-Only Audit** | **Implemented & documented** | [PHYSICS_UPGRADE_AUDIT.md](file:///D:/agy/AeroTwin/docs/PHYSICS_UPGRADE_AUDIT.md) |
| **M2 — Artifact Recovery & PyTorch Repair** | **Implemented & verified** | 51 files restored (SHA-256 verified); `torch 2.1.2+cpu` repaired in Python 3.11.7; `digital_twin_3d_v2.html` preserved untouched. |
| **M3 — Test Fix, Registry Reconstruction & Independent PINN v2 Validation** | **Completed** | See full verification details below. |
| **M4 — Expose `ThermalPINN` v2 API + 3-Mode 3D Dashboard View** | **Planned** | Not started in M3 per scope. |
| **M5 — Compressible Fluid-Flow Physics Engine (`fluid_flow.py`, `fluid_pinn.py`)** | **Planned** | Blocked on volumetric fluid velocity/density data & verified BCs for validation. |
| **M6 — Conjugate Heat Transfer (`heat_transfer.py`) & Volumetric Solid Mesh** | **Planned / Blocked** | Blocked on solid-blade tetrahedral mesh, alloy properties, and non-adiabatic BCs. |
| **M7 — Thermoelastic Structural Mechanics (`structural_mechanics.py`)** | **Planned / Blocked** | Blocked on solid mesh, alloy mechanical constants, and structural BCs. |
| **M8–M10 — Multi-Physics Engine, UI Modes & Full Validation Docs** | **Planned** | — |

---

## 2. Milestone 3 — Exact Commands Executed

1. **Test Fix:** Updated `backend/tests/test_api.py` (`test_all_row_task_combinations_and_consistency`) to branch on `art["cfg"]["model_type"]`: uses `.predict()` for scikit-learn KNN models and actual `torch.no_grad()` + `art["scaler"].transform_x(...)` + `art["scaler"].inverse_y(...)` for `SurfaceMLP3D`. No fake `.predict()` method was added to `SurfaceMLP3D`, and `backend/app/` was not modified.
2. **Phase 9 Registry Reconstruction:** Executed `reconstruct_phase9_registry.py` using `data/processed/eee_hpt_airfoil_surface_clean.csv`, exact `build_buffered_spatial_block_split` / `build_buffered_axial_extrap_split`, `FROZEN_SELECTION`, and `checkpoints/phase5_per_row/p7_bmB_extrap_Rotor_1_mlp.pt` → wrote `checkpoints/phase9/aerotwin_model_registry_phase9.json`.
3. **Independent `ThermalPINN` v2 Validation:** Executed `validate_pinn_v2.py` against `checkpoints/aerotwin_pinn_v2_checkpoint.pt`, `models/pinn/aerotwin_pinn_v2_weights.pt`, `models/pinn/aerotwin_pinn_v2_metadata.json`, `results/metrics/evaluation_metrics_v2.json`, and `results/predictions/test_predictions_v2.csv`.
4. **Backend Test Suite:** `& "C:\Users\mroff\AppData\Local\Programs\Python\Python311\python.exe" -m pytest backend/tests/ -v`
5. **Health & Registry Check:** `TestClient` probe of `GET /api/health` and `GET /api/registry`.

---

## 3. Reconstructed Phase 9 Model Registry (`checkpoints/phase9/aerotwin_model_registry_phase9.json`)

| Task | Blade Row | Selected Model | Benchmark | MAE [K] | RMSE [K] | R² | Mean Bias [K] | P95 \|Err\| [K] | Pearson r |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `interpolation` | `Stator_1` | `5-NN` | Benchmark A (4 mm buffer) | 0.7373 | 1.7435 | 0.8237 | -0.3858 | 3.2249 | 0.9151 |
| `interpolation` | `Rotor_1` | `10-NN` | Benchmark A (4 mm buffer) | 2.9521 | 3.9523 | 0.5003 | +1.3786 | 8.2122 | 0.7533 |
| `interpolation` | `Stator_2` | `10-NN` | Benchmark A (4 mm buffer) | 2.0088 | 2.7344 | 0.6377 | -0.7736 | 5.4648 | 0.8470 |
| `interpolation` | `Rotor_2` | `5-NN` | Benchmark A (4 mm buffer) | 2.2966 | 3.1096 | 0.7108 | -0.2626 | 6.4746 | 0.8453 |
| `extrapolation` | `Stator_1` | `10-NN` | Benchmark B (3.5 mm buffer) | 2.9101 | 3.5870 | 0.0199 | +0.4873 | 7.4971 | 0.2500 |
| `extrapolation` | `Rotor_1` | `Independent_MLP` | Benchmark B (3.5 mm buffer) | 4.9286 | 6.4763 | 0.4860 | -0.0726 | 14.0598 | 0.7059 |
| `extrapolation` | `Stator_2` | `5-NN` | Benchmark B (3.5 mm buffer) | 3.6371 | 5.0235 | -0.3452 | +3.1467 | 11.5411 | 0.5477 |
| `extrapolation` | `Rotor_2` | `10-NN` | Benchmark B (3.5 mm buffer) | 3.9714 | 4.8798 | 0.8212 | +0.1211 | 10.1743 | 0.9075 |

---

## 4. Independent `ThermalPINN` v2 Reproduction & Validation

### A. Numerical Checkpoint Integrity (PASS)
- `max |ckpt["model_state_dict"] - weights.pt| = 0.00000000e+00`
- `scaler_params` identical between checkpoint and `aerotwin_pinn_v2_metadata.json`, and match reconstructed `train_df` to machine epsilon (`≤ 9.021e-17` on `x_min`/`x_max`, `0.0` on `T_min`/`T_max`).
- Strict `load_state_dict` succeeded (`missing=[]`, `unexpected=[]`, **`66,817` params**, `in_dim=4`, `hidden_dim=128`, `num_hidden_layers=5`, `Tanh`, `out_dim=1`).
- Exact alignment across all **`2,100`** test rows (`row_align=True`, `max coord diff=0.0 m`, `max target diff=0.0 K`).
- Local CPU vs. Colab GPU CSV reproduction (`test_predictions_v2.csv`): **`max diff = 0.000291 K`**, **`mean diff = 0.000060 K`**, zero non-finite outputs.
- Difference vs. `evaluation_metrics_v2.json`: `MAE diff = 3.08e-06 K`, `RMSE diff = 9.49e-07 K`, `R² diff = 1.82e-09`, `Max Err diff = 0.0 K`.

### B. Split Integrity & Proximity Check
- `clean = 20,992` | `train = 16,792` | `val = 2,100` | `test = 2,100`
- Exact node overlaps: `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`.
- Nearest-neighbor Euclidean distances:
  - `Train → Test`: `min = 0.2075 mm`, `median = 6.3727 mm`, `P95 = 13.6487 mm`, `max = 14.9716 mm`.
  - `Val → Test`: `min = 0.1012 mm`, `median = 0.9931 mm`, `P95 = 2.7104 mm`, `max = 4.3613 mm` *(expected because `val_df` and `test_df` randomly split the same middle 20% `z_m` band 50/50)*.

### C. Overall & Per-Row Recalculated Metrics (Bias = `Pred - Actual`)

| Split / Row | N | MAE [K] | RMSE [K] | R² | Mean Bias [K] | Max \|Err\| [K] | Target Std [K] | Pred Std [K] | Pearson r | Row-Mean Base MAE [K] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train (Overall)** | 16,792 | 17.4297 | 24.3432 | 0.971556 | -0.0053 | 123.0443 | — | — | — | — |
| **Val (Overall)** | 2,100 | 14.8165 | 20.3668 | 0.980027 | +1.8710 | 58.6237 | — | — | — | — |
| **Test (Overall)** | 2,100 | **14.5760** | **20.0494** | **0.980761** | **+1.9434** | **58.6431** | — | — | — | **4.3048** *(row-mean)* |
| **Test — `Stator_1`** | 525 | 13.9846 | 17.1270 | **-17.1926** | -4.3167 | 39.7751 | 4.015 | 18.824 | 0.6335 | 3.600 |
| **Test — `Rotor_1`** | 525 | 17.2739 | 23.1906 | **-15.0974** | +15.2852 | 57.3833 | 5.780 | 20.052 | 0.5665 | 4.824 |
| **Test — `Stator_2`** | 525 | 17.0000 | 25.2274 | **-30.7078** | -10.8886 | 58.6431 | 4.480 | 24.523 | 0.4715 | 3.737 |
| **Test — `Rotor_2`** | 525 | 10.0454 | 11.8473 | **-2.9091** | +7.6936 | 27.8936 | 5.992 | 12.920 | 0.7858 | 5.059 |

### D. Root Cause of Global `R² = +0.980761` vs. All Per-Row `R² < 0`
**Law of Total Variance Decomposition on Test Set (`N = 2,100`):**
- $\text{SST}_{\text{total}} = 43,877,461.26\text{ K}^2$
- $\text{SST}_{\text{between rows}} = 43,822,068.55\text{ K}^2$ (**`99.874%`** of total variance!)
- $\text{SST}_{\text{within rows}} = 55,392.72\text{ K}^2$ (**`0.126%`** of total variance!)
- $\text{SSE}_{\text{total}} = 844,157.10\text{ K}^2$
- Global $R^2 = 1 - \text{SSE}_{\text{total}} / \text{SST}_{\text{total}} = \mathbf{+0.980761}$
- Pooled Within-Row $R^2 = 1 - \text{SSE}_{\text{total}} / \text{SST}_{\text{within}} = \mathbf{-14.2395}$

**Interpretation:**
1. The metric calculation itself is **correct** (not a bug, not target misalignment).
2. **`99.874%`** of global variance is the inter-stage step across the 4 blade rows (`~1583 → 1199 K`).
3. Within each row, `ThermalPINN` v2 has **non-trivial rank correlation (`r = 0.47` to `0.79`)**, but its global cross-row smoothing produces large opposing row biases (`Rotor_1: +15.29 K`, `Stator_2: -10.89 K`, `Rotor_2: +7.69 K`, `Stator_1: -4.32 K`) and **2.2×–5.5× over-dispersed predicted standard deviations**, making its `MSE` (`140–636 K²`) far larger than the true intra-row variance (`16–36 K²`).
4. By comparison, a **trivial constant row-mean baseline** achieves global `R² = 0.998738` (`MAE = 4.30 K`, `RMSE = 5.14 K`), and the **Phase 9 per-row models** achieve **`0.74–2.95 K` MAE** in interpolation and **`2.91–4.93 K` MAE** in axial extrapolation.
5. Note also that `Train` (`MAE = 17.43 K`, `Max = 123.04 K`) has higher max error than `Test` (`MAE = 14.58 K`, `Max = 58.64 K`) because the hot leading-edge extrema on `Rotor_1` (`1568.56 K`) and `Rotor_2` (`1369.53 K`) lie in the outer spanwise `z_m` training regions rather than the held-out middle 20% `z_m` band.

---

## 5. Unresolved Problems & Scientific Limitations

1. **Per-Row Accuracy of `ThermalPINN` v2:** Underperforms both a constant row-mean baseline (`4.30 K` vs `14.58 K` MAE) and Phase 9 per-row models (`0.74–4.93 K`). Global `R²` must never be presented alone as evidence of local accuracy.
2. **Steady-State Adiabatic Surface Data Only:** `sol_time = 0.0`, `WallTemperature[K] = 0.0`; no solid-blade interior temperatures, alloy properties, volumetric meshes, or CHT boundary conditions exist in the NASA archives.
3. **Not Yet Integrated in Backend/Frontend:** `ThermalPINN` v2 is verified locally in Python but not yet exposed via `POST /api/pinn/thermal/predict` or rendered alongside Actual CFD in 3D (planned for Milestone 4).
4. **Live Server Restart Required:** Any `uvicorn` instance started prior to registry reconstruction / `torch` repair should be restarted to reflect `registry_loaded_from_file: true` and `8/8` models available.

---

## 6. Executed Verification Results (Milestone 3)

- **Pytest Suite:** `C:\Users\mroff\AppData\Local\Programs\Python\Python311\python.exe -m pytest backend/tests/ -v` → **`8 passed in 20.82s`** (including `test_all_row_task_combinations_and_consistency` exercising `SurfaceMLP3D` via its real PyTorch forward path).
- **Health Endpoint (`TestClient`):** `status="ok"`, `registry_loaded_from_file=True`, all `8/8` `(task, blade_row)` entries `available=True`.
- **Registry Endpoint (`TestClient`):** `registry_from_file=True`, `entries=8`.

---

## 7. Milestone 4 — `ThermalPINN` v2 Dashboard Integration

- **Created:**
  - `backend/app/services/pinn_thermal_service.py` — strict CPU `ThermalPINN` v2 loader (`66,817` params, zero KNN fallback, finite input checks, spatial + `time_s != 0.0` OOD warnings, surface error comparison).
  - `backend/tests/test_pinn_thermal.py` — 5 tests covering `/api/models/status`, Colab CSV reproduction (`10` rows across all 4 blade rows, `< 0.001 K`), OOD/invalid inputs, missing-checkpoint error handling (no fallback), and `/api/pinn/thermal/surface`.
- **Modified:**
  - `backend/app/main.py` — added `POST /api/pinn/thermal/predict`, `GET /api/models/status`, `GET /api/pinn/thermal/surface`.
  - `frontend/src/types/aerotwin.ts`, `frontend/src/services/api.ts`, `frontend/src/index.css`, `frontend/src/visualizations/TurbineAssemblyScene.tsx`, `frontend/src/App.tsx` — integrated 3 modes (`Actual CFD Temp`, `PINN v2 Predicted`, `Absolute Error |Pred-CFD|`), shared Kelvin scale, sequential error colormap, OOD grey vertex tint, click-to-inspect CFD vs PINN vs `|Error|` readout, experimental query form, and `ThermalPINN v2 Status & Validation Limitations` table.
- **Verification:**
  - `pytest backend/tests/ -v` → **`13 passed in 26.70s`**.
  - `npm run build` (`tsc -b && vite build`) → **exited `0` (`dist/assets/index-D1M9WDoJ.js`)**.
  - Protected `results/plots/digital_twin_3d_v2.html` SHA-256 unchanged: `b086174b4ebc25f80f940d83d19276089926f6b27ab522416528ed8216e3be0b`.
  - **Not verified in this turn:** Automated headless-browser WebGL click-through of the 3 new modes (restart `uvicorn` to load the new endpoints, then refresh `http://localhost:5173`).
