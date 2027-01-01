# AeroTwin — Final System Architecture

## 1. High-Level Platform Overview

```text
+------------------------------------------------------------------------------+
|                       DATA & PROVENANCE SOURCES                              |
|  1. NASA EEE-HPT-2_Stage.zip (Git LFS)                                       |
|     -> data/processed/eee_hpt_airfoil_surface_clean.csv (20,992 rows)        |
|     -> data/processed/turbine_assembly_cache.json (179 KB LFS-free fallback) |
|  2. NASA Anemometry_data.zip & IR_data.zip (Stage 3 flat-plate rig)          |
|     -> 10,995 real xT-probe observations (non-dimensional X/D, Y/D, Z/D, θ)  |
|  3. Stage 4 conformal Gmsh 2.2 meshes (results/stage4_solid_thermal/)        |
+------------------------------------+-----------------------------------------+
                                     |
                                     v
+------------------------------------------------------------------------------+
|                    FASTAPI BACKEND (backend/app/main.py)                     |
|  - AeroTwinInferenceService: 8 frozen Phase 9 models (7 KNN + 1 MLP)         |
|    loaded once at startup; cKDTree OOD severity classification               |
|  - PinnThermalService: ThermalPINN v2 CPU loader (66,817 params, experimental)|
|  - ThermalAnalyticsEngine: stats, histograms, cKDTree BFS hotspot clustering |
|  - benchmark_service.py: read-only unified_benchmark_summary.json loader     |
|  - sensor_report.py: read-only Stage 3 Anemometry report/points/slices       |
|  - geometry_metadata.py: verified blade surface area/volume/alloy registry   |
|  - Structured request & startup logging (aerotwin.api)                       |
+------------------------------------+-----------------------------------------+
                                     | HTTPS JSON / WebSocket (/ws/predict)
                                     v
+------------------------------------------------------------------------------+
|         REACT 18 + TYPESCRIPT + VITE + THREE.JS FRONTEND (frontend/)         |
|  Workspace 1: 360° NASA EEE-HPT Turbine Assembly (240 instanced blades)      |
|    - Actual CFD / Experimental PINN v2 / |PINN v2 - CFD| modes               |
|    - Click-to-inspect + Thermal Analytics + Predict & Side-by-Side Compare   |
|    - Live Performance & Unified Benchmark Table (/api/benchmark/summary)     |
|  Workspace 2: Flat-Plate Film-Cooling Sensor Rig (Stage 3)                   |
|    - 10,995 real NASA Anemometry points, 2D planar Delaunay slices, IR wall  |
|    - Strictly separated from rotating HPT turbine geometry                   |
+------------------------------------------------------------------------------+
```

## 2. Offline Physics, Meshing & Structural FEM Subsystems

| Subsystem | Location | Scope |
|---|---|---|
| Fluid & thermal PDE residuals | `src/physics/fluid_thermal.py` | Analytically verified incompressible & compressible PDE residuals (PyTorch autograd) |
| Stage 2 3D PIV/thermal PINNs | `src/models/{film_cooling_3d,br_conditioned,thermal_advection_diffusion}_pinn.py` | Flat-plate film-cooling rig (`BR=1`, `BR=2`, LOPO) |
| Stage 3 real sensor adapter | `src/data/{sensor_pipeline,nasa_sensor_adapter}.py` | Provenance-gated SI ingestion & wire-offset alignment |
| Stage 4 solid thermal & meshing | `src/geometry/{solid_blade_mesh,volumetric_mesh,gmsh_blade_mesher}.py`, `src/physics/solid_thermal.py`, `src/models/solid_cht_pinn.py` | Conformal Gmsh meshes & analytical 400:1 CHT slab benchmark |
| Stage 5 PyTorch constitutive/residual | `src/physics/thermoelasticity.py` | Autodiff thermoelasticity verification |
| Stage 5.1–5.3 SciPy structural FEM | `backend/app/geometry/gmsh_reader.py`, `backend/app/physics/{structural_mechanics,structural_loads,structural_fem,structural_validation}.py` | Gmsh reader, P1 tetrahedral thermoelastic solver, centrifugal/pressure loading, T-dependent isotropic tables, closed-form analytical validation |

*(Note: `src/physics/thermoelasticity.py` is the PyTorch autodiff residual module, whereas `backend/app/physics/structural_*.py` is the SciPy sparse P1 FEM solver. They are complementary and intentionally separate. `frontend/src/visualizations/TurbineScene.tsx` is a preserved legacy viewer superseded by `TurbineAssemblyScene.tsx`.)*

## 3. Hosting Architecture (Configured)

- **Backend:** Render (`render.yaml`, `rootDir: backend`, `requirements-prod.txt` with `torch==2.1.2+cpu`, health check `/api/health`).
- **Frontend:** Vercel (`frontend/vercel.json`, Vite SPA rewrite, `VITE_API_URL` build-time env var).
- **LFS-free startup:** `load_turbine_assembly_with_fallback()` prefers a valid `EEE-HPT-2_Stage.zip` and falls back to `data/processed/turbine_assembly_cache.json`.
