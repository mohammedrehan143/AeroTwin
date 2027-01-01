# AeroTwin — Progress Log

## 21 December 2026

### Dataset work

Today, we worked on adding the turbine simulation resources required for AeroTwin and organizing the project's data foundation.

The two primary NASA resources selected for the project are:

1. **NASA EEE 2-Stage High-Pressure Turbine (HPT) CFD dataset** — intended to provide turbine flow and CFD simulation data for the turbine-specific modelling workflow.
2. **NASA EEE Geometry, Grid and Boundary Conditions** — intended to provide turbine geometry, computational grid information and simulation boundary-condition inputs.

These resources support the planned workflow:

- Preparing turbine geometry and computational meshes.
- Inspecting and preprocessing CFD variables and boundary conditions.
- Identifying the available thermal and flow quantities for PINN inputs and validation.
- Building the data pipeline for turbine-blade thermal prediction.

### Why these datasets matter

AeroTwin aims to use physics-informed machine learning to predict turbine-blade thermal behaviour and support subsequent mechanical-stress analysis. The NASA EEE resources provide turbine-specific simulation and geometry context rather than relying only on generic or synthetic data.

### Next steps

- Verify the downloaded files, archive contents and dataset licences/source documentation.
- Organize original files under `data/raw/` without modifying them.
- Record file names, formats, units and variable descriptions in `data/README.md`.
- Preprocess the required geometry, mesh, CFD and boundary-condition variables.
- Identify or generate suitable transient thermal observations for PINN training.
- Define material properties and a structural reference model for thermal-stress validation.

### Dataset scope note

The NASA Film Cooling infrared dataset remains an optional supplementary source for experimental thermal validation. It is not a substitute for the EEE turbine geometry and CFD resources.

---

*This log records the dataset work and the project's current direction. Dataset-specific file inventories and preprocessing results should be added after the repository's raw data files have been verified.*

## 23 December 2026

### Physics-based model and PINN training plan

We discussed the governing physics that will guide AeroTwin's turbine-blade thermal prediction model. The current starting point is a **transient solid heat-conduction PINN**, with the option to extend it to a coupled conjugate heat-transfer (CHT) model after the available CFD data, boundary conditions and material properties have been verified.

#### 1. Solid heat-conduction equation

The proposed starting equation for temperature inside the turbine blade is:

\[
\rho_s c_{p,s}\frac{\partial T_s}{\partial t}
=
\nabla\cdot(k_s\nabla T_s)
\]

where:
- \(\rho_s\): solid material density
- \(c_{p,s}\): solid specific heat capacity
- \(T_s\): blade temperature
- \(k_s\): thermal conductivity
- \(t\): time

This equation describes transient heat diffusion within the blade. For constant, isotropic conductivity, the diffusion term can be simplified to \(k_s\nabla^2 T_s\).

#### 2. PINN prediction and physics residual

The neural network will take spatial coordinates and time as inputs and predict temperature:

\[
T_\theta(x,y,z,t)
\]

The corresponding physics residual is:

\[
R_T =
\rho_s c_{p,s}\frac{\partial T_\theta}{\partial t}
-
\nabla\cdot(k_s\nabla T_\theta)
\]

The physics loss penalizes this residual at interior collocation points:

\[
L_{physics}=\frac{1}{N_f}\sum_{i=1}^{N_f}|R_T^{(i)}|^2
\]

Derivatives can be calculated using PyTorch automatic differentiation.

#### 3. Training objective

The proposed combined loss is:

\[
L_{total}
=
\lambda_d L_{data}
+
\lambda_p L_{physics}
+
\lambda_b L_{boundary}
\]

- **Data loss:** matches available measured or CFD-derived temperature observations.
- **Physics loss:** encourages predictions to satisfy the governing heat equation.
- **Boundary loss:** enforces specified temperature, heat-flux or convection boundary conditions.

The weights \(\lambda_d\), \(\lambda_p\) and \(\lambda_b\) will need to be selected and validated during training.

#### 4. Possible coupled fluid-solid model (CHT)

If the selected CFD data and project scope support it, the model can be extended to include heat transfer from the hot gas to the blade. A simplified fluid energy equation is:

\[
\rho_f c_{p,f}
\left(
\frac{\partial T_f}{\partial t}
+
\mathbf{u}\cdot\nabla T_f
\right)
=
\nabla\cdot(k_f\nabla T_f)
\]

For an incompressible-flow approximation, the continuity and momentum equations are:

\[
\nabla\cdot\mathbf{u}=0
\]

\[
\rho_f\left(
\frac{\partial\mathbf{u}}{\partial t}
+
\mathbf{u}\cdot\nabla\mathbf{u}
\right)
=
-\nabla p+\mu\nabla^2\mathbf{u}
\]

At an ideal fluid-solid interface, temperature and normal heat flux are continuous:

\[
T_f=T_s
\]

\[
-k_f\nabla T_f\cdot\mathbf{n}
=
-k_s\nabla T_s\cdot\mathbf{n}
\]

These are simplified relations. Actual turbine gas flow may be compressible, turbulent and affected by rotation, so the final fluid model must match the dataset and operating conditions.

#### 5. Planned training workflow

1. Verify which temperature, flow, geometry and boundary-condition variables are actually present in the NASA resources.
2. Establish units, coordinate systems, material properties and operating conditions.
3. Begin with the solid heat-conduction PINN if sufficient thermal observations and boundary conditions are available.
4. Use PyTorch to predict temperature and calculate derivatives through automatic differentiation.
5. Train using data, physics and boundary-condition losses.
6. Validate predictions against held-out observations or an appropriate reference simulation.
7. Consider coupled CHT only when the required fluid-side data and interface conditions are available.

#### 6. Thermal-stress extension

Temperature predictions may later be used in a thermoelastic model to estimate thermal stress. This requires material properties such as Young's modulus, Poisson's ratio and thermal expansion coefficient, along with mechanical constraints and boundary conditions. Thermal stress is therefore a planned downstream component, not something determined by the heat equation alone.

### Current modelling decision

The **transient solid heat-conduction equation is the proposed initial physics foundation**, not yet a fully finalized production model. The exact governing equations, assumptions, loss terms and boundary conditions must be finalized after inspecting the dataset contents and confirming that the necessary thermal information is available. Coupled CHT remains a planned extension rather than an already implemented feature.

---

## 25 December 2026

### Single-notebook PINN architecture and dataset inspection

We restructured the AeroTwin repository to consolidate the entire machine learning and PINN development workflow into one self-contained Jupyter Notebook:

- **Main development notebook:** `notebooks/AeroTwin_PINN_Development.ipynb` (24 ordered sections covering environment setup, dataset inspection, preprocessing, physical parameters, governing PDE, PINN architecture, automatic differentiation, residual and weighted losses, collocation sampling, Adam training, evaluation metrics, visualizations, checkpoint saving, and model export).
- **Single-kernel, self-contained execution:** All imports, reusable classes (`MinMaxScaler4D`, `HeatConductionEquation`, `ThermalPINN`), and helper functions live inside the notebook, supporting both local CPU/GPU and Google Colab execution without external project model imports.
- **Supporting directory layout:** Added `data/raw/`, `data/processed/`, `notebooks/`, `models/pinn/`, `checkpoints/`, `results/plots/`, `results/predictions/`, `results/metrics/`, `src/`, `configs/`, `tests/`, and `requirements.txt` while preserving all existing datasets (`EEE-HPT-2_Stage.zip`, `EEE_Files.zip`) and documentation.

### Dataset inspection findings (`EEE-HPT-2_Stage.zip`)

- Inspected `ads_results/EEE-HPT-{0,1,2,3}-SURFDATA.plt` (Tecplot `#!TDV112` binary files for Stage 1 Stator, Stage 1 Rotor, Stage 2 Stator, and Stage 2 Rotor).
- Each file contains `Airfoil SurfData` (5,248 surface points) and two `Wall SurfData` zones (4,556 points each) with 18 variables including `X`, `Y`, `Z` (in mm), `StaticPressure[kPa]`, `StaticTemperature[K]`, `HeatFlux[Kcal/M^2/H]`, `WallTemperature[K]`, and `Area-{X,Y,Z}[mm^2]`.
- `WallTemperature[K]` is `0.0` (adiabatic-wall CFD setup) and `sol_time` is `0.0` across all 4 blade rows, confirming that the CFD surface data are **steady-state** rather than transient interior solid temperature labels.
- Accordingly, the notebook implements the candidate transient heat-conduction PDE (`∂T / ∂t = α ∇²T`) with an explicit `regime_mode` switch (`"steady"` for `α ∇²T = 0` on the steady CFD surface data, and `"transient"` ready for time-dependent data), and parameterizes solid superalloy properties as configurable reference values pending final material specification.

### Training and validation status

Initial PINN implementation and training have commenced. The current model is an experimental physics-informed implementation. Its predictive validity for internal turbine-blade temperatures has not yet been established because the inspected CFD dataset contains steady-state surface quantities rather than verified transient solid-temperature observations.

Further validation of the physical domain, material properties, heat-flux interpretation and boundary conditions is required before interpreting its predictions as actual blade temperatures. In particular, selecting a steady-state mode does not by itself establish that a solid heat-conduction equation is valid on the available CFD surface data. The equation, domain and boundary conditions must be physically consistent.

---

### Phase 1–7 Audit and PINN v2 Notebook Upgrade

- **Phase 1 Engineering Audit (`EEE_Files.zip` & `EEE-HPT-2_Stage.zip`):** Confirmed `EEE-GE-grids_BCs.docx`, `MESH_DIAGNOSTICS.DAT`, `MESH-DEBUG.DATA`, `blade0.agf`–`blade3.agf`, and `hpt.STL` (20,081 triangles, mm) represent **gas-phase fluid meshes and surface CAD only**, with adiabatic walls (`TWAL=0.0`, `BC-flag=0`) and no solid-blade interior volume mesh, no solid thermal labels, and no solid alloy properties.
- **Phase 2 PINN Audit:** Identified why the initial 1,500-epoch run yielded `Test MAE = 127.88 K` and `R² = 0.000904`:
  1. Contradictory Neumann heat-flux penalty (`-k_s grad_T · n = q_flux_bc`) on Dirichlet surface points caused an initial boundary loss of `1,626.88`, collapsing `grad_T -> 0`.
  2. PDE residual normalization (`-alpha * laplacian_T / dT_scale`) produced `O(1e-9)` values, making `L_physics` negligible.
  3. Collocation points sampled empty inter-row gas gaps across the global bounding box.
  4. Random node splitting leaked adjacent surface coordinates across train/val/test.
- **Phase 3–7 Updates in `notebooks/AeroTwin_PINN_Development.ipynb`:**
  - Reorganized into the 15-section self-contained structure (AST-verified, `nbformat`-validated, no fabricated outputs).
  - Reframed honestly as an experimental steady-state CFD surface-temperature surrogate.
  - Replaced contradictory Neumann BC with clean Dirichlet surface-temperature BCs, dimensionless $\mathcal{O}(1)$ PDE residual scaling, blade-row-domain collocation sampling, leakage-free spanwise (`z_m`) holdout evaluation, early stopping, Plotly 3D digital twin visualization, and versioned `aerotwin_pinn_v2_checkpoint.pt` export (preserving `aerotwin_pinn_checkpoint.pt`).

---

### Phase 10 — Interactive 3D Dashboard & FastAPI Inference Backend

- **FastAPI Backend (`backend/app/main.py`):** Implemented environment-configurable Phase 9 model registry & inference service (`/api/health`, `/api/registry`, `/api/geometry`, `/api/predict`, `/api/predict/batch`, `/api/history`) using `EEE-HPT-2_Stage.zip` surface data and `cKDTree` OOD coverage warnings.
- **Backend Tests (`backend/tests/test_api.py`):** Verified startup, geometry loading, all KNN row/task combinations, batch prediction, history, invalid inputs (422), and OOD warning triggers (`4 passed` via `pytest`).
- **React + Three.js Dashboard (`frontend/`):** Built dark technical dashboard with Overview, 3D Blade Visualization (`@react-three/fiber` + `@react-three/drei`), Temperature Prediction, Model Performance, and Prediction History pages.
- **Documentation (`docs/DASHBOARD_AND_API.md`):** Documented installation, local startup, API endpoints, model registry, dataset/geometry limitations, and environment variables.

---

### Full 360° NASA EEE 2-Stage HPT Assembly Upgrade

- **Backend (`GET /api/assembly`):** Extended `backend/app/services/cfd_loader.py` and `inference.py` to serve the real NASA `hub.csv` / `shroud.csv` flowpath profiles, exact `NBLADE` counts (`46, 76, 48, 70`) and RPMs (`0, 12400, 0, 12400`) from `blade0.agf`–`blade3.agf`, and closed solid-capped `SURFDATA.plt` aerodynamic blade meshes (`0.20 MB` payload).
- **Frontend (`TurbineAssemblyScene.tsx` + `App.tsx`):** Upgraded the 3D view into a complete cutaway 2-stage HPT assembly with:
  - Four full 360° instanced blade rings (240 real NASA blades via `THREE.InstancedMesh` in 4 draw calls).
  - Multi-stepped machined central rotating shaft and exact `hub.csv` drum.
  - Thick-walled titanium cutaway outer casing (`shroud.csv`) with flanges, stiffening ribs, cross-section end caps, and instanced hex bolt rings.
  - Translucent inlet/exhaust annular airflow streamlines, aerospace floating glass HUD panels, stage callouts, exploded view, blade inspection mode (highlighting the 1 CFD source blade vs circumferential replicas), and camera preset transitions (`3D`, `2D`, `Cross-Section`, `Thermal View`).
- **Verification:** `pytest backend/tests/test_api.py` (`5 passed`).

---

### Phase 10 — Thermal Analytics, Hotspot Detection & Full-Res Inspection

- **Backend (`backend/app/services/analytics.py`, `main.py`):** Added `GET /api/analytics` (real `SURFDATA.plt` `min/max/mean/std/median/P95`, 24-bin histograms, global + per-row hottest/coldest nodes, and `cKDTree` BFS hotspot region clustering) and `POST /api/inspect` (full-resolution `41 × 128` = `5,248`-node CFD lookup returning original node ID, `(x_m, y_m, z_m)`, and `StaticTemperature[K]`).
- **Frontend (`App.tsx`, `TurbineAssemblyScene.tsx`):** Added **Thermal Analytics** dashboard page (global extremes, configurable percentile/radius controls, 4-row stats table, 2×2 temperature histograms, clustered hotspot table), 3D hotspot peak markers on source blades, and full-res `POST /api/inspect` click lookup.
- **Verification:** `python -m pytest backend/tests/ -v` → **`8 passed`**; live `/api/analytics` verified (`7` hotspot regions, global peak `1588.298 K` on `Stator_1 #4861`).

---


---

## 28 December 2026

### Overall project completion snapshot

**Estimated overall completion: approximately 68% (planning estimate, not a test-derived metric).**

This estimate reflects the current eight-stage project plan and the distinction between implemented components, validated scientific results, remaining integration work, and release readiness. It should be revised as each stage's acceptance criteria are met.

| Stage | Scope | Current status | Remaining work |
|---|---|---|---|
| 1 | Project foundation, dataset inspection and baseline | **Complete** | No major foundation work outstanding. |
| 2 | Fluid/thermal PINN development and robustness validation | **Complete** | Preserve the validated results and documented assumptions. |
| 3 | Sensor/data integration and turbine visualization foundations | **Complete** | Continue integration testing as later stages are added. |
| 4 | 3D solid-blade thermal modelling, conformal volumetric meshes and CHT/PINN validation | **Implementation complete; scientific scope still qualified** | Close remaining evidence gaps and validate against appropriate real blade/operating-condition data. The analytical and illustrative FEM/PINN benchmarks must not be presented as real-turbine validation. |
| 5 | Thermoelastic stress and deformation modelling | **Next major stage; not yet accepted as complete** | Implement and validate temperature-to-structural coupling, mechanical constraints, material-property provenance, stress and deformation outputs. |
| 6 | Integrated digital-twin dashboard | **Substantial implementation exists; refinement/integration ongoing** | Finish the requested dashboard experience, ensure the 3D assembly and physical surfaces render clearly, connect simulation outputs and controls, and verify all views against backend data. |
| 7 | Real-time inference, performance and end-to-end validation | **Partially implemented** | Complete end-to-end benchmarks, latency/resource checks, robustness tests and acceptance thresholds for the integrated application. |
| 8 | Deployment, documentation and final release | **Partially implemented** | Complete deployment verification, reproducible setup, release checks, limitations documentation and final acceptance testing. |

### Evidence recorded in the repository

- Stages 2 and 3 have prior validation and integration work recorded in this progress log and the associated notebooks, reports and tests.
- Stage 4 work is represented by the conformal tetrahedral meshes, mesh/convergence plots, solid thermal reports and the local commit `a11bf3924a254c6bd70091288669c64b727d329a` (`fix(stage4): enforce conformal tetrahedral meshes and validate solid PINN`). This establishes implementation and benchmark evidence, not unrestricted validation against real operating turbine measurements.
- The repository already contains a React/Three.js turbine dashboard, FastAPI inference endpoints, full 360-degree assembly visualization, thermal analytics, hotspot inspection and backend tests. Therefore, dashboard development is **not** accurately described as wholly unstarted.
- The repository also contains inference-performance and unified-validation artifacts under `results/validation/`, plus deployment and dashboard documentation. These are meaningful foundations, but do not by themselves establish final production release readiness.

### Important interpretation

The 68% figure is a high-level planning estimate only. It is not a percentage of tests passed, code completed, or scientific validity established. A stage should be marked complete only when its implementation, validation evidence, integration and documented acceptance criteria are satisfied.

In particular:

1. A successful analytical or illustrative benchmark is not equivalent to validation on real turbine operating data.
2. A visually complete dashboard is not evidence that every displayed physical quantity is scientifically validated.
3. Existing inference benchmarks and deployment configuration do not mean end-to-end release acceptance is complete.
4. Stage 5 thermoelastic stress/deformation remains the next major scientific milestone.

**Next planned milestone:** begin Stage 5 thermoelastic modelling using the qualified Stage 4 temperature/thermal fields, with explicit material-property provenance and mechanically defensible boundary conditions.


## 30 December 2026

### Stage 5 — Thermoelastic constitutive foundation started

- Added `backend/app/physics/structural_mechanics.py` with 3D isotropic
  linear-elastic stiffness, thermal strain, stress calculation and von Mises
  stress utilities.
- Added `backend/tests/test_structural_mechanics.py` covering constitutive
  matrix symmetry/positive definiteness, free thermal expansion, constrained
  heating, von Mises stress and invalid inputs.
- Added `docs/STAGE5_THERMOELASTIC_FOUNDATION.md` describing the equations,
  assumptions, limitations and acceptance gates.
- No turbine alloy constants or mechanical boundary conditions were invented.
  Test material values are synthetic fixtures only.
- This is the start of Stage 5, not completion of structural FEM, displacement
  solving, centrifugal loading, or real-turbine stress validation.

**Next:** establish traceable temperature-dependent material properties and
mechanical constraints, then implement and verify a solid-mesh equilibrium
solver before connecting structural outputs to the dashboard.

## 01 January 2027

### Stage 5.2 — Structural mesh integration and independent analytical validation

- Added `backend/app/geometry/__init__.py` and `backend/app/geometry/gmsh_reader.py`
  implementing strict Gmsh tetrahedral mesh parsing (ASCII 2.x, ASCII 4.1, and
  validated binary 2.x for the existing Stage 4 conformal `.msh` files), zero-based
  connectivity conversion, explicit SI-metre unit conversion, `$NodeData`
  (`is_boundary_node`) parsing, and full orientation/volume/connectivity/topology
  validation without ever silently discarding or flipping invalid elements.
- Extended `backend/app/physics/structural_fem.py` (preserving existing Stage 5
  APIs unchanged) with configurable BC builders (`build_plane_fixed_dofs`,
  `build_radial_band_fixed_dofs`), independent element internal-force residual
  decomposition, `StructuralSummary`, `MeshThermoelasticSimulationResult`, and
  `solve_thermoelastic_mesh`.
- Added `backend/app/physics/structural_validation.py` with independent closed-form
  3D continuum linear-elastic/thermoelastic benchmarks (uniaxial tension patch test,
  linear-gradient thermoelastic bar, and Saint-Venant pure bending) plus a
  coarse/medium/fine mesh-refinement study using verified 4×4×4 Duffy
  Gauss-Legendre quadrature (exact through degree 5).
- Added `backend/tests/test_gmsh_reader.py` (12 new tests) and ran the full
  backend suite with `PYTHONPATH=backend`: **`55 passed in 48.14s`**.
- Added `validation/run_stage5_2_mesh_integration.py` and generated artifacts under
  `results/stage5_structural/` (`mesh_validation_report.json`,
  `blade_structural_results.json`, `analytical_validation_report.json`,
  `mesh_convergence_report.json`, convergence plot, and compressed NPZ field
  archives). All four Stage 4 conformal meshes (`Stator_1`, `Rotor_1`, `Stator_2`,
  `Rotor_2`) passed validation with SHA-256 unchanged.
- Documented methodology, results, P1 shear-locking findings, scientific
  restrictions (`MA754` orthotropic requirement, `René 150` temperature-dependent
  data gap, strict separation from NASA adiabatic CFD data), and reproducibility
  commands in `docs/STAGE5_2_MESH_INTEGRATION.md`.
- **Scientific scope note:** Stage 5.2 completes mesh integration and independent
  analytical verification of the P1 isotropic solver. Real rotating-blade
  structural validation remains **blocked** pending traceable alloy tables,
  internal cooling-channel CAD, verified mechanical mounts/loads, and independent
  turbine FEA/experimental reference data.

### Stage 5.3 — Advanced thermo-mechanical loading and T-dependent materials

- Added `TemperatureDependentIsotropicMaterial` in `backend/app/physics/structural_mechanics.py`
  for user-supplied piecewise-linear `E(T)`, `nu(T)`, `alpha(T)`, and `rho(T)` tables
  with exact piecewise-linear thermal strain integration, strict bounds checking
  (`extrapolation_policy="raise"` default), and a guard preventing `MA754` from being
  marked as validated isotropic data.
- Added `backend/app/physics/structural_loads.py` implementing exact P1 centrifugal
  body-force assembly (`CentrifugalLoadSpec`, arbitrary axis/origin, constant/element/
  nodal density) and exterior-only boundary surface pressure traction assembly
  (`PressureLoadSpec`, outward-normal verification via Gauss divergence theorem, zero
  internal faces loaded).
- Extended `backend/app/physics/structural_fem.py` (fully backwards-compatible) and
  `backend/app/physics/structural_validation.py` with analytical benchmarks for a 3D
  spinning bar (coarse/medium/fine refinement), hydrostatic & one-sided surface
  pressure, and temperature-dependent constrained/free expansion.
- Added `backend/tests/test_stage5_3_thermomechanical.py` and executed the full
  backend suite (`PYTHONPATH=backend`): **`61 passed in 28.85s`**.
- Added `validation/run_stage5_3_thermomechanical.py` and saved artifacts under
  `results/stage5_3_thermomechanical/` covering all four conformal blade meshes
  under `thermal_only`, `centrifugal_only`, `pressure_only`, and
  `combined_thermal_mechanical` cases (explicitly synthetic inputs, NOT validated
  NASA blade stresses), linear superposition checks (`~1e-14` to `1e-13`), a
  synthetic `Rotor_1` T-dependent demo, analytical convergence, and SHA-256
  preservation checks for Stage 4 and Stage 5.2 artifacts.
- Documented methodology, results, P1 shear-locking limitations, and scientific
  restrictions in `docs/STAGE5_3_ADVANCED_THERMOMECHANICAL_LOADING.md`.

### Final Delivery — Hardening, APIs, Dashboard Integration & Documentation

- Completed Phase A read-only audit (`docs/FINAL_COMPLETION_AUDIT.md`) and plan
  (`docs/FINAL_IMPLEMENTATION_PLAN.md`) verifying actual HEAD (`2151fa7`) and
  confirming Week 4 unified benchmark, Stages 2–5.3 physics/FEM, and Stage 3 real
  sensor pipeline were already implemented and intact.
- Added `backend/tests/conftest.py` so `python -m pytest tests/ backend/tests/ -v`
  runs cleanly from repo root without requiring manual `PYTHONPATH`.
- Hardened `backend/app/services/inference.py` with symmetric bbox warnings,
  structured `ood_severity` (`in_domain` / `expected_extrapolation` /
  `extreme_ood`), explicit `units`, `model_status`, and registry `validation_metrics`.
- Added `backend/app/services/benchmark_service.py`, `GET /api/benchmark/summary`,
  `POST /api/compare` (CFD vs Phase 9 primary vs experimental `ThermalPINN v2`),
  structured startup/request logging (`aerotwin.api`), and refreshed
  `GET /api/roadmap/status`.
- Wired `GET /api/benchmark/summary`, `POST /api/compare`, and `ood_severity`
  badges into `frontend/src/App.tsx`, `api.ts`, and `types/aerotwin.ts`; added
  `"typecheck"` / `"lint"` scripts in `frontend/package.json`.
- Verified `104 passed` on the full root-level run (only failure was an outdated
  string assertion in `test_roadmap_and_ws.py`, updated and re-verified `2 passed`),
  `npm run lint` (exit `0`), `npm run build` (exit `0`), local E2E smoke test
  across all endpoints and 8/8 `(blade_row, task)` combinations, and SHA-256
  invariance of 6 key checkpoints/datasets/benchmark outputs.
- Published `docs/FINAL_SYSTEM_ARCHITECTURE.md`, `docs/API_DOCUMENTATION.md`,
  `docs/DEPLOYMENT_GUIDE.md`, `docs/FINAL_TEST_REPORT.md`,
  `docs/KNOWN_LIMITATIONS.md`, and updated `README.md`.
- **Cloud deployment note:** Render/Vercel configs are verified locally; live
  public URL verification remains pending user cloud account deployment.

### Roadmap Integration — Stages 4, 5.2/5.3, 6 & 7 Live Dashboard Wiring

- Added `backend/app/services/roadmap_artifacts.py` and read-only FastAPI endpoints:
  `GET /api/stage4/summary`, `GET /api/stage5/summary`,
  `GET /api/stage5/field/{blade_row}/{load_case}` (exterior-only boundary extraction,
  volume-weighted nodal von Mises & displacement fields), and
  `GET /api/performance/benchmark`.
- Ran `validation/run_stage7_streaming_benchmark.py` and recorded real CPU/HTTP/WebSocket
  latency & memory metrics in `results/validation/stage7_streaming_and_latency.json`
  (`startup 1,139.74 ms`, `peak Python traced RAM 19.27 MB`, `WS 100 frames`:
  `mean 8.40 ms`, `p50 7.60 ms`, `p95 16.44 ms`, `119.1 req/s`; zero fabricated CFD
  speedup ratios).
- Added interactive **Physics & Stages** workspace in the React + Three.js dashboard
  (`StagesWorkspaceView.tsx` + `StructuralMeshScene.tsx`): 3D Stage 5.2/5.3 conformal
  blade stress/displacement viewer (loudly watermarked *Synthetic Verification Only —
  Not NASA Blade Stress*), Stage 4 conformal mesh & CHT summary, Stage 7 live
  WebSocket `/ws/predict` streaming latency tester, and live Stages 1–8 roadmap table.
- Added `backend/tests/test_roadmap_stage_apis.py` (`5/5` passed alongside
  `test_roadmap_and_ws.py`), verified `npm run lint` & `npm run build` (exit `0`),
  captured live headless-Chrome screenshots (`0` `.err-box` errors), and updated
  `docs/IMPLEMENTATION_ROADMAP.md` to reflect actual Stages 1–8 progress accurately.
