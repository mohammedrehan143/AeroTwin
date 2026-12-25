# AeroTwin — Phase 0 Complete Project Audit (`PHYSICS_UPGRADE_AUDIT.md`)

> **Audit Scope:** Strictly read-only technical audit of `D:\agy\AeroTwin` prior to the multi-physics turbine digital twin upgrade. No existing backend, frontend, notebook, dataset, or checkpoint files were modified during this audit.

---

## 1. Current Architecture

```text
EEE-HPT-2_Stage.zip / data/processed/eee_hpt_airfoil_surface_clean.csv
        │
        ▼
backend/app/services/cfd_loader.py       # Pure-Python #!TDV112 parser, hub/shroud profiles, Phase 7 splits
        │
        ├── backend/app/services/analytics.py   # Real 41x128 stats, BFS hotspot clustering, exact node lookup
        └── backend/app/services/inference.py   # 7 KNN models + 1 SurfaceMLP3D (Rotor_1 extrapolation)
        │
        ▼
backend/app/main.py                      # FastAPI (/api/health, /api/registry, /api/geometry, /api/assembly,
        │                                #          /api/analytics, /api/inspect, /api/predict, /api/predict/batch, /api/history)
        ▼
frontend/src/App.tsx + TurbineAssemblyScene.tsx  # React 18 + TypeScript + Vite + React Three Fiber (240 instanced blades)
```

- **Research Notebook:** `notebooks/AeroTwin_PINN_Development.ipynb` (57 cells; Phases 1–9).
- **Local Checkpoints (`checkpoints/`, `models/pinn/`):** All 51 recovery artifacts restored and SHA-256 verified (`aerotwin_pinn_checkpoint.pt`, `aerotwin_pinn_v2_checkpoint.pt`, 28 `phase5_per_row/*_mlp.pt`, 5 `phase8/shared_*.pt`, metadata JSONs, metrics JSONs, prediction CSVs).
- **Protected Assets:** `results/plots/digital_twin_3d_v2.html` (`5,748,773` B, custom header banner), `EEE-HPT-2_Stage.zip`, `EEE_Files.zip`, and all existing checkpoints.

---

## 2. Implemented Physics & Analytical Capabilities

| Component | Status | Evidence |
|---|---|---|
| **3D Airfoil Surface CFD Visualization** | Implemented & verified | Real `41 × 128` `SURFDATA.plt` geometry, `hub.csv`, `shroud.csv`, `blade0–3.agf` (`46/76/48/70` = 240 instanced blades). |
| **Thermal Analytics & Hotspot Clustering** | Implemented & tested (`8/8` prior tests) | `GET /api/analytics` (min/max/mean/std/median/P95, 24-bin histograms, `cKDTree` BFS hotspot clusters) and `POST /api/inspect` (full-res 5,248-node lookup). |
| **Candidate Heat-Conduction PINN (`ThermalPINN` v2)** | Trained in Colab; **verified locally** (`diff = 0.000072 K` vs. Colab) | `4 -> 128×5 (Tanh) -> 1` (`66,817` params), steady-state normalized Laplacian regularization (`regime_mode="steady"`). **Not yet exposed via FastAPI endpoint.** |
| **Per-Row ML Surrogates (`SurfaceMLP3D`, KNN)** | Restored & loaded (`8/8` routes `available: True`) | `7` KNN routes + `1` `SurfaceMLP3D` (`p7_bmB_extrap_Rotor_1_mlp.pt`, `12,801` params) with `cKDTree` OOD distance warnings. |

---

## 3. Missing Physics

1. **Compressible Fluid-Flow Solver (`fluid_flow.py`, `fluid_pinn.py`):** No mass ($\partial \rho/\partial t + \nabla\cdot(\rho\mathbf{u})=0$), momentum, viscous stress tensor $\tau$, ideal-gas EOS, or rotating-frame (Coriolis/centrifugal) rotor equations exist.
2. **Fluid Energy & Conjugate Heat Transfer (`heat_transfer.py`):** No coupled fluid-solid interface continuity ($T_f = T_s$, $-k_f \nabla T_f \cdot \mathbf{n} = -k_s \nabla T_s \cdot \mathbf{n}$). Existing `HeatFlux` is near-zero residual from an **adiabatic-wall** CFD run (`TWAL = 0.0`).
3. **Volumetric Solid Heat Conduction:** Only gas-phase surface `StaticTemperature[K]` exists; no internal blade temperature field is modeled or measured.
4. **Thermoelastic Structural Mechanics (`structural_mechanics.py`):** No thermal strain ($\alpha(T-T_{\text{ref}})\mathbf{I}$), displacement $\mathbf{u}$, elasticity tensor $\mathbf{C}$, stress tensor $\sigma$, Von Mises stress, or equilibrium ($\nabla\cdot\sigma+\mathbf{b}=0$).
5. **Multi-Physics Orchestrator (`multiphysics_engine.py`):** No sequential or coupled multi-physics pipeline.
6. **Uncertainty Quantification:** Current `cKDTree` nearest-neighbor distance is a geometric coverage check only—not a calibrated uncertainty estimate (no ensembles/MC dropout/conformal intervals).

---

## 4. Dataset Limitations

Inspected `data/processed/eee_hpt_airfoil_surface_clean.csv` (`20,992` rows, `29` columns) and `EEE-GE-grids_BCs.docx`:
- **Columns available:** `X, Y, Z`, `StaticPressure[kPa]`, `StaticTemperature[K]`, `HeatFlux[Kcal/M^2/H]`, `Y+`, `WallTemperature[K]`, `SkinFriction(-X/-Y/-Z)`, `Area-(X/Y/Z)[mm^2]`, `WallVelocity-(X/Y/Z)[m/s]`, `sol_time`, `blade_row_id`, `blade_row`, SI conversions (`x_m, y_m, z_m, t_s, T_K, q_flux_W_m2, P_Pa`).
- **Surface-only, NOT volumetric:** No 3D interior fluid or solid volume points.
- **Strictly steady-state:** `sol_time` unique values = **`[0.]`**. No transient data exists.
- **Adiabatic walls:** `WallTemperature[K]` unique values = **`[0.]`**. `StaticTemperature[K]` is gas recovery temperature, **not** solid blade metal temperature.
- **No density (`ρ`) or bulk fluid velocity (`u`) field** (`WallVelocity` is zero on stators and solid-body rotation on rotors).
- **No solid material properties** ($\rho_s, c_{p,s}, k_s(T), E, \nu, \alpha_{\text{CTE}}$) or cooling-hole boundary conditions are provided in either NASA archive.

---

## 5. Geometry Limitations

- **Source Blades:** `SURFDATA.plt` contains **1** simulated blade per row (`41 × 128 = 5,248` nodes). Remaining blades in the 240-blade 360° ring (`46, 76, 48, 70`) are circumferential geometric replicas for visual continuity only.
- **Volumetric Mesh:** **Missing.** `EEE-HPT-2_Stage.zip` has structured fluid-passage diagnostics (`MESH_DIAGNOSTICS.DAT`) only; `EEE_Files.zip` has surface CAD (`hpt.STL` 20,081 triangles in local mm origin; IGES files in inches with unaligned datum offsets). No solid tetrahedral blade mesh exists.
- **Procedural Framing:** Central stepped shaft, casing ribs/flanges/bolts, and airflow ribbons are procedural aerospace framing around the real `hub.csv` and `shroud.csv` profiles.

---

## 6. Checkpoint Compatibility & Validation Discrepancy

- **`aerotwin_pinn_v2_checkpoint.pt` (`66,817` params):** Loads strictly (`missing=[]`, `unexpected=[]`) in `torch 2.1.2+cpu`; reproduces Colab `test_predictions_v2.csv[0]` to within **`0.000072 K`**. Contains `scaler_params` (`x_min`, `x_max`, `T_min`, `T_max`).
- **`p7_bmB_extrap_Rotor_1_mlp.pt` (`12,801` params):** Loads cleanly in `AeroTwinInferenceService` (`available: True`). Risk: does **not** embed `RowScaler3D` internally; relies on exact `eee_hpt_airfoil_surface_clean.csv` order.
- **`shared_*.pt` (Phase 8, 5 files, `29,217` params):** Valid on disk, not yet wired in backend.
- **Missing File:** `checkpoints/phase9/aerotwin_model_registry_phase9.json` (absent from Colab bundle; reconstructible deterministically).
- **Per-Row Negative $R^2$ Explained:** Global `R² = 0.980761` reflects the `422.27 K` inter-stage axial temperature drop (`1588 → 1166 K`). Within individual rows (e.g. `Stator_1` std = `3.81 K`, `Stator_2` std = `5.75 K`), a `14–25 K` error exceeds intra-row variance, producing negative per-row $R^2$ (`-2.91` to `-30.71`).

---

## 7. Dependencies & Environment

- **Python Interpreter:** `C:\Users\mroff\AppData\Local\Programs\Python\Python311\python.exe` (`3.11.7`, system install).
- **Working:** `torch 2.1.2+cpu` (repaired, `CUDA=False`), `fastapi`, `uvicorn`, `pydantic`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `pytest`, `httpx`, `node v24.14.0`, `npm 11.16.0`.
- **Missing Optional Tools:** `pyyaml` (check before YAML configs), `gmsh` / `meshio` (for future CAD-to-solid meshing).

---

## 8. Risks

1. **Test Assertion Drift:** `backend/tests/test_api.py:53` fails now that `(Rotor_1, extrapolation)` returns HTTP `200` with `SurfaceMLP3D` (test assumes `.predict()`).
2. **Physical Mislabeling Risk:** Applying solid conduction, Navier–Stokes, or thermoelastic stress to adiabatic gas-surface `StaticTemperature[K]` without solid meshes/alloy data/BCs would fabricate physics. All missing inputs must stay clearly marked as illustrative placeholders or disabled states.
3. **No Local GPU:** Heavy new PINN training should be executed on Colab GPU or small CPU budgets; local backend is CPU-only (`torch 2.1.2+cpu`).
4. **Live Uvicorn Process Stale:** Any `uvicorn` started before PyTorch repair must be restarted to load `torch 2.1.2+cpu`.

---

## 9. Files to Modify vs. Create & Recommended Milestone Sequence

### Files to Modify (in subsequent milestones)
- `backend/tests/test_api.py` (fix line 53 for `SurfaceMLP3D` consistency check).
- `backend/app/services/inference.py` & `backend/app/main.py` (expose `POST /api/pinn/thermal/predict`, `/api/models/status`, and later multi-physics routes).
- `frontend/src/App.tsx` & `frontend/src/visualizations/TurbineAssemblyScene.tsx` (add **Actual CFD / PINN Predicted / `|Error|`** modes; keep unavailable physics modes explicitly disabled).
- `docs/IMPLEMENTATION_STATUS.md` & `README.md`.

### New Files to Create (phased)
- `backend/app/services/pinn_thermal_service.py` (Milestone 3/4)
- `backend/app/physics/fluid_flow.py`, `backend/app/models/fluid_pinn.py`, `backend/config/fluid_conditions.yaml` (Milestone 5)
- `backend/app/geometry/`, `backend/app/physics/heat_transfer.py` (Milestone 6)
- `backend/app/physics/structural_mechanics.py`, `backend/config/materials.yaml` (Milestone 7)
- `backend/app/services/multiphysics_engine.py` (Milestone 8)
- `docs/IMPLEMENTATION_STATUS.md`, `docs/PHYSICS_MODELS.md`, `docs/ARCHITECTURE.md`, `docs/API_REFERENCE.md`, `docs/MODEL_VALIDATION.md`, `docs/DATASET_AND_GEOMETRY.md`, `docs/SCIENTIFIC_LIMITATIONS.md`

### Proposed Milestone Order
- **Milestone 1 (Done):** Complete read-only audit (`docs/PHYSICS_UPGRADE_AUDIT.md`) and preserve existing assets.
- **Milestone 2 (Done):** Restore verified artifacts & repair `torch 2.1.2+cpu` + verify checkpoint loading.
- **Milestone 3 (Recommended Next):** Fix `test_api.py:53`, reconstruct `checkpoints/phase9/aerotwin_model_registry_phase9.json`, independently verify `ThermalPINN` v2 overall + per-row metrics (MAE/RMSE/R²/bias/max error), and document why per-row $R^2 < 0$.
- **Milestone 4:** Add `pinn_thermal_service.py` + `POST /api/pinn/thermal/predict` + `/api/models/status` and add 3-mode **Actual CFD / PINN Predicted / `|Error|`** visualization in the dashboard.
- **Milestone 5–10:** Implement modular, tested compressible fluid-flow, CHT, thermoelastic structural, and multi-physics engine interfaces (with explicit placeholder configs and honest disabled UI states where real volumetric/material/CHT data are unavailable).
