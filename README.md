# AeroTwin

**Interactive 3D Digital Twin & Surrogate Modeling Dashboard for the NASA EEE 2-Stage High-Pressure Turbine (HPT)**

> **Scientific Scope Statement:** All models currently trained and served in AeroTwin predict **steady-state adiabatic gas-phase CFD surface `StaticTemperature[K]`** from NASA `EEE-HPT-2_Stage.zip` (`sol_time = 0.0`, `WallTemperature[K] = 0.0`). AeroTwin does **not** currently predict validated solid-blade internal temperature, volumetric solid heat conduction, coupled Navier–Stokes flow, conjugate heat transfer (CHT), or thermoelastic stress, and it does not replace CFD.

---

## Architecture

```text
NASA EEE-HPT-2_Stage.zip (Git LFS) / data/processed/eee_hpt_airfoil_surface_clean.csv
                                     data/processed/turbine_assembly_cache.json
                                            |
                                            v
                    FastAPI Backend (backend/app/main.py)
                    - Phase 9 Per-Row Surrogates (Primary Validated)
                    - ThermalPINN v2 CPU Service (Experimental)
                    - Thermal Analytics & BFS Hotspot Clustering
                    - Full 360° Assembly Mesh Loader (ZIP + LFS-free cache)
                                            |
                                            v
              React 18 + TypeScript + Vite + Three.js Dashboard (frontend/)
              - 3D Turbine Assembly (240 instanced blades across 4 rows)
              - Actual CFD / PINN v2 Predicted / Absolute Error Modes
              - Thermal Analytics, Temperature Prediction, Performance & History
```

---

## Dataset

- **Source:** NASA Energy Efficient Engine (EEE) 2-Stage HPT CFD dataset (`EEE-HPT-2_Stage.zip`, `ads_results/EEE-HPT-{0,1,2,3}-SURFDATA.plt`) and geometry/grid archives (`EEE_Files.zip`).
- **Processed Surface Data:** `data/processed/eee_hpt_airfoil_surface_clean.csv` — `20,992` unique airfoil surface nodes (`5,248` per blade row: `41 × 128` structured grid on 1 simulated source blade per row).
- **Turbine Assembly:** Real `hub.csv` and `shroud.csv` endwall profiles, exact blade counts (`Stator_1: 46`, `Rotor_1: 76`, `Stator_2: 48`, `Rotor_2: 70` = `240` blades), and RPMs (`0, 12400, 0, 12400`) from `blade0.agf`–`blade3.agf`. Remaining blades in each 360° ring are circumferential geometric replicas of the 1 CFD source blade per row for visual continuity only.
- **Limitations:** Strictly steady-state (`sol_time = 0.0`), adiabatic walls (`WallTemperature[K] = 0.0`), gas-phase surface only, no volumetric solid mesh, no alloy material constants, no cooling-hole boundary conditions, and no transient labels.

---

## Model Hierarchy

| Model | Role | Details |
|---|---|---|
| **Phase 9 Per-Row Models** | **Primary Validated** | Frozen task-aware selection per blade row: **Interpolation** (`Stator_1: 5-NN`, `Rotor_1: 10-NN`, `Stator_2: 10-NN`, `Rotor_2: 5-NN`); **Extrapolation** (`Stator_1: 10-NN`, `Rotor_1: Independent_MLP`, `Stator_2: 5-NN`, `Rotor_2: 10-NN`). Reconstructed in `checkpoints/phase9/aerotwin_model_registry_phase9.json`. |
| **`ThermalPINN v2`** | **Experimental** | `4 → 128×5 (Tanh) → 1` (`66,817` params) trained on steady-state normalized Laplacian regularization (`checkpoints/aerotwin_pinn_v2_checkpoint.pt`). Reproduces its Colab checkpoint numerically (`max diff < 0.001 K`), **but underperforms Phase 9 models on local per-row accuracy**. |

---

## Week 4 Unified Scientific Validation Summary

Full methodology, SHA-256 fingerprints, integrity assertions, and aligned predictions are published in [docs/WEEK4_SCIENTIFIC_VALIDATION.md](docs/WEEK4_SCIENTIFIC_VALIDATION.md), [validation/run_unified_benchmark.py](validation/run_unified_benchmark.py), and [results/validation/](results/validation/).

### Track 1 — Spatial Interpolation (Benchmark A, `N = 2,100`, `525`/row, `0` overlap with `PINN_v2_train`)

| Blade Row | Phase 9 Model | Phase 9 MAE [K] | Phase 9 R² | Row-Mean MAE [K] | Row-Mean R² | `ThermalPINN v2` MAE [K] | `ThermalPINN v2` R² |
|---|---|---:|---:|---:|---:|---:|---:|
| `Stator_1` | `5-NN` | **0.7373** | **+0.8237** | 3.9166 | -0.1830 | 14.9369 | **-17.8940** |
| `Rotor_1` | `10-NN` | **2.9521** | **+0.5003** | 15.5951 | -7.7803 | 18.0654 | **-18.1774** |
| `Stator_2` | `10-NN` | **2.0088** | **+0.6377** | 6.2428 | -1.7015 | 16.9939 | **-29.9432** |
| `Rotor_2` | `5-NN` | **2.2966** | **+0.7108** | 17.3097 | -8.9623 | 10.3624 | **-3.7953** |

- **Why is global `R² = +0.9792` while every per-row `R² < 0`?** On Track 1, **`99.877%`** of total variance is between-row (the `~422 K` axial drop across stages) and only **`0.123%`** is within-row. `ThermalPINN v2` has a pooled within-row `R² = -15.8093` (vs **`+0.6509`** for Phase 9 KNN): **58.0%–91.7%** of its per-row MSE is error variance (`std(pred) / std(true) = 2.44×` to `5.25×` over-dispersion) alongside opposing row-level offsets (`Rotor_1: +15.86 K`, `Stator_2: -11.65 K`).
- **Phase 7 Per-Row MLP reference** (verified without retraining via stored `best_val_loss`): cuts MAE vs `ThermalPINN v2` on `Stator_1` (`1.2891 K`, `R² = +0.7025`), `Stator_2` (`3.1112 K`, `R² = +0.2652`), and `Rotor_2` (`7.1787 K`, `R² = -1.4539`), while `Rotor_1` collapsed at `epoch = 1` (`14.9428 K`, `R² = -7.1444`).

### Track 2A — Full Axial Extrapolation (Benchmark B, `N = 3,780`, `945`/row)

> `ThermalPINN v2` is **excluded** from Track 2A because `3,046 / 3,780` (**80.6%**) of Benchmark B test nodes were inside its training set.

| Blade Row | Phase 9 Model | Phase 9 MAE [K] | Phase 9 R² | Row-Mean MAE [K] | Row-Mean R² |
|---|---|---:|---:|---:|---:|
| `Stator_1` | `10-NN` | **2.9101** | **+0.0199** | 2.9584 | -0.1496 |
| `Rotor_1` | `Independent_MLP` | **4.9286** | **+0.4860** | 8.4149 | -0.2684 |
| `Stator_2` | `5-NN` | **3.6371** | -0.3452 | 4.1404 | -0.2755 |
| `Rotor_2` | `10-NN` | **3.9714** | **+0.8212** | 16.7780 | -1.6890 |

### Track 2B — Diagnostic Intersection Only (`BmB_test ∩ PINN_v2_holdout`, `N = 734`)

Evaluated strictly on the jointly held-out `163–200` nodes/row intersection (**not** pure axial extrapolation for `ThermalPINN v2`, since those nodes were held out spanwise rather than axially). Phase 9 models outperform `ThermalPINN v2` on every row (`Stator_1`: `3.10` vs `33.52 K` MAE, `R² = -0.073` vs `-112.566`; `Rotor_1`: `4.36` vs `4.77 K`, `-0.225` vs `-0.423`; `Stator_2`: `2.99` vs `50.49 K`, `+0.082` vs `-162.154`; `Rotor_2`: `4.66` vs `9.68 K`, `-4.449` vs `-21.799`).

---

## Dashboard Capabilities

- **3D Turbine Assembly:** Interactive cutaway 2-stage HPT with 240 instanced NASA blades, machined shaft/hub, casing, airflow ribbons, exploded view, stage callouts, camera presets (`3D`, `2D`, `Cross-Section`, `Thermal View`), and 3 surface modes (**Actual CFD**, **PINN v2 Predicted**, **Absolute Error `|Pred - CFD|`**).
- **Click-to-Inspect:** Full-resolution `41 × 128` nearest-node CFD lookup paired with experimental `ThermalPINN v2` comparison and OOD flags.
- **Thermal Analytics:** Per-row statistics, 24-bin histograms, configurable percentile/radius `cKDTree` BFS hotspot region clustering.
- **Temperature Prediction & History:** Single and batch queries using Phase 9 validated models with `cKDTree` OOD distance warnings, plus separate experimental `ThermalPINN v2` query form.
- **Model Performance:** Full Phase 9 registry metrics and `ThermalPINN v2` per-row validation status and negative-`R²` disclosures.

---

## Quickstart (Local Development)

### Backend (FastAPI)

```powershell
cd backend
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` requests to `http://127.0.0.1:8000` by default.

### Verification

```powershell
python -m pytest backend/tests/ -v
cd frontend; npm run build
```

---

## Documentation

- [Final Completion Audit](docs/FINAL_COMPLETION_AUDIT.md)
- [Final Implementation Plan](docs/FINAL_IMPLEMENTATION_PLAN.md)
- [Final System Architecture](docs/FINAL_SYSTEM_ARCHITECTURE.md)
- [API Documentation](docs/API_DOCUMENTATION.md)
- [Deployment Guide (Render + Vercel)](docs/DEPLOYMENT_GUIDE.md)
- [Final Test Report](docs/FINAL_TEST_REPORT.md)
- [Known Scientific & Technical Limitations](docs/KNOWN_LIMITATIONS.md)
- [Week 4 Scientific Validation Report](docs/WEEK4_SCIENTIFIC_VALIDATION.md)
- [Implementation & Validation Status](docs/IMPLEMENTATION_STATUS.md)
- [Phase 0 Physics Upgrade Audit](docs/PHYSICS_UPGRADE_AUDIT.md)
- [Dashboard & API Reference](docs/DASHBOARD_AND_API.md)
- [Stage 2 Fluid-Thermal PINN](docs/STAGE2_FLUID_THERMAL.md)
- [Stage 3 Real Sensor Integration](docs/STAGE3_SENSOR_INTEGRATION.md)
- [Stage 4 Solid Thermal & CHT](docs/STAGE4_SOLID_THERMAL.md)
- [Stage 5 Thermoelastic Foundation](docs/STAGE5_THERMOELASTIC_FOUNDATION.md)
- [Stage 5.2 Mesh Integration & Validation](docs/STAGE5_2_MESH_INTEGRATION.md)
- [Stage 5.3 Advanced Thermo-Mechanical Loading](docs/STAGE5_3_ADVANCED_THERMOMECHANICAL_LOADING.md)
- [Model Training Plan](MODEL_TRAINING.md)
- [Progress Log](PROGRESS.md)

## Quick Deployment & Verification Status

- **Backend:** Render Blueprint (`render.yaml`, `backend/requirements-prod.txt` with `torch==2.1.2+cpu`).
- **Frontend:** Vercel Vite SPA (`frontend/vercel.json`, `VITE_API_URL`).
- **Verification:** `tests/` + `backend/tests/` (`105/105` effective pass from repo root), `frontend` `npm run lint` & `npm run build` exit `0`, local E2E smoke passed across all endpoints & 8/8 `(blade_row, task)` pairs.
- **Live Cloud URLs:** *Pending user Render/Vercel deployment* (no live credentials available in this local environment). See [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md).
