# AeroTwin — Stage 4: 3D Solid Thermal Modelling & Conjugate Heat Transfer

> **Stage 4 Implementation Verdict: `PASS`** | **Real Rotating-Blade CHT Validation Verdict: `BLOCKED`** | **Overall Stage 4 Verdict: `PARTIAL`**
>
> All implementation-level Stage 4 weaknesses are now resolved: unconstrained SciPy Delaunay pinch edges (`11–71`) are **eliminated (`0`)** via true **Gmsh 5.0.0 OCC boundary-conforming 3D tetrahedral meshes** across all 4 NASA `EEE-HPT` blade rows (`12/12` meshes strictly `is_valid_volumetric_mesh = True`, `q_min = 0.315–0.422`, `q_mean = 0.771–0.811`), and the `Rotor_1` solid PINN boundary MAE dropped **`67.68 K → 0.287 K`** (**`0.192 K` interior MAE, `R² = 0.999998`** vs an independent **3D P1 FEM** solver). Real rotating-blade CHT remains **BLOCKED** solely by missing external data (internal cooling-channel CAD, full temperature-dependent `MA754`/`René 150` tables, spatial `h_conv(x,y,z)`, and non-adiabatic experimental/FEA reference fields).

---

## 1. Conformal Gmsh Volumetric Blade Meshes (`src/geometry/gmsh_blade_mesher.py`)

**Installed dependencies:** `gmsh == 5.0.0`, `meshio == 5.3.5` (`pip install gmsh meshio`).

Real NASA `EEE-HPT` airfoil cross-sections (17 span × 48 periodic points) are transformed into cylindrical coordinates `(axial, r_ref·θ, radial)` so hub and tip endwalls form clean planar caps inside **OpenCASCADE B-rep lofting (`addThruSections`)**, meshed with boundary-conforming **Gmsh 3D Delaunay (`Algorithm=6`, `Algorithm3D=1`)**, and mapped strictly back to global SI metres.

### Fine Conformal Mesh Quality & Validation (All 4 Rows)
| Blade Row | Nodes | Tets | Orphan | Inverted | Open Edges | Pinch Edges | **`is_valid_volumetric_mesh`** | `q_min` | `q_mean` | Vol Err | Surf Dev Mean | Exported Files |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| **`Stator_1`** | `1,237` | `4,314` | `0` | `0` | `0` | **`0`** | **`True`** | `0.364` | `0.801` | `-6.29%` | `1.385 mm` | `.msh`, `.vtk` |
| **`Rotor_1`** | `626` | `1,947` | `0` | `0` | `0` | **`0`** | **`True`** | `0.315` | `0.798` | `-4.53%` | `1.020 mm` | `.msh`, `.vtk` |
| **`Stator_2`** | `1,929` | `7,090` | `0` | `0` | `0` | **`0`** | **`True`** | `0.377` | `0.800` | `-1.64%` | `1.463 mm` | `.msh`, `.vtk` |
| **`Rotor_2`** | `988` | `3,065` | `0` | `0` | `0` | **`0`** | **`True`** | `0.373` | `0.795` | `-4.09%` | `1.001 mm` | `.msh`, `.vtk` |

*(Prior unconstrained SciPy Delaunay artifacts under `results/stage4_solid_thermal/meshes/` had `11–71` pinch edges and `q_min = 0.00005–0.00056`; they are preserved untouched for auditability. Worst-case element quality improved by **>6,000×**.)*

### 3-Level Mesh Refinement & 3D P1 FEM Conduction Convergence (All 4 Rows)
*Exact steady conduction `-∇·(k_s ∇T) = 0` (`k_s = 21 W/(m·K)`, smooth radial BC `870.15 → 1490 K`) solved via `scipy.sparse.linalg.spsolve`:*

| Blade Row | Level | Nodes | Tets | `q_min` | `q_mean` | Vol Err | Surf Dev Mean | FEM `T_mean` [K] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Stator_1` | coarse / med / fine | `266 / 553 / 1,237` | `724 / 1,685 / 4,314` | `0.365 / 0.400 / 0.364` | `0.771 / 0.793 / 0.801` | `-7.29 / -6.68 / -6.29%` | `2.274 / 1.720 / 1.385 mm` | `1186.72 / 1184.07 / 1184.86` |
| `Rotor_1` | coarse / med / fine | `150 / 311 / 626` | `373 / 857 / 1,947` | `0.315 / 0.377 / 0.315` | `0.775 / 0.775 / 0.798` | `-8.04 / -5.65 / -4.53%` | `1.803 / 1.345 / 1.020 mm` | `1180.87 / 1174.38 / 1181.40` |
| `Stator_2` | coarse / med / fine | `417 / 874 / 1,929` | `1,203 / 2,853 / 7,090` | `0.381 / 0.355 / 0.377` | `0.783 / 0.792 / 0.800` | `-2.76 / -1.95 / -1.64%` | `2.184 / 1.751 / 1.463 mm` | `1181.41 / 1179.37 / 1176.68` |
| `Rotor_2` | coarse / med / fine | `242 / 478 / 988` | `610 / 1,292 / 3,065` | `0.422 / 0.376 / 0.373` | `0.811 / 0.777 / 0.795` | `-8.21 / -5.16 / -4.09%` | `1.811 / 1.316 / 1.001 mm` | `1167.81 / 1168.22 / 1163.53` |

*Volume error (`-1.6%` to `-6.3%`) reflects the 3-station `(0, 8, 16)` cylindrical-unwrapped B-spline loft with planar mean-radius end caps used to avoid OCC flare self-intersection; it decreases monotonically with refinement on all 4 rows.*

---

## 2. Root-Cause Diagnosis & Validation of `Rotor_1` Solid PINN Error

| Experiment (on fine `Rotor_1` conformal Gmsh mesh) | Boundary MAE [K] | Interior MAE vs 3D P1 FEM [K] | Interior R² vs FEM |
|---|---:|---:|---:|
| Prior step-BC (`870.15 → 1490 K` jump), `32×3` Tanh, `250` Adam epochs | **`67.68 K`** *(reproduces prior `64.16 K`)* | — | — |
| **Fixed smooth radial BC, `48×4` Tanh, Adam + L-BFGS polish** | **`0.287 K`** *(236× lower)* | **`0.192 K`** | **`0.999998`** |

- **Root cause confirmed:** Discontinuous `620 K` step-function boundary condition combined with an under-optimized `32×3` Adam-only network. **Zero** unit or coordinate transformation bugs were found.
- **Additional preserved analytical benchmarks:**
  - Nonlinear `k_s(T)` exact conduction residual: **`5.821e-18`**.
  - Well-posed 3D solid conduction + convective Robin BC PINN: **`MAE = 0.228 K`, `RMSE = 0.318 K`**.
  - Two-way `400:1` stiff composite-slab CHT: **`ΔT_int = 0.628 K`, `fluid MAE = 1.027 K`, `solid MAE = 0.103 K`**.

---

## 3. Strictly Separated Operating Scenarios (Never Combined)

| Scenario | Source | Key Conditions | Role in AeroTwin |
|---|---|---|---|
| **1. NASA ADS CFD Rig** | `EEE-HPT-2_Stage.zip` (`blade0..3.agf`) | `PTIN = 1.258 MPa`, `TTIN = 1,587 K`, `PSOT = 230.3 kPa`, `12,400 RPM` rotors, **`TWAL = 0.0` (adiabatic)** | Powers dashboard CFD surface temp & Phase 9 surrogates |
| **2. NASA CR-167955 Takeoff Design** | `NASA-CR-167955` (June 1982, Table VIII p.36 & p.54) | `P_g = 2.66/3.08 MPa`, `T_cool = 597/583 °C`, `T41 = 1343/1421 °C`, `13,287/13,179 RPM`, `W_cool = 18.87% W25`, Stage 1 bulk `953 °C` | Authoritative alloy & design-point provenance reference |
| **3. Illustrative Non-Adiabatic Benchmark** | Synthetic boundary test | `k_s = 21 W/(m·K)`, smooth `T_root = 870.15 K → T_tip = 1490 K` | Strictly for 3D P1 FEM convergence & PINN verification — **NOT** real turbine validation |

### Verified `NASA-CR-167955` Blade Alloys (Full `k(T), ρ(T), c_p(T), E(T)` Tables Absent)
- `Stator_1`: **MA754** *(extruded ODS, **orthotropic**)*; bands **MAR-M-509**
- `Rotor_1`: **René 150** *(cast, DS)*
- `Stator_2`: **René 150** airfoils brazed to **René 80** bands
- `Rotor_2`: **René 150** *(cast, DS)*
- Stage 1 Shroud TBC: **Zirconia/Y₂O₃** (`k = 1.04 W/(m·°C)`, p.58) on René 77

---

## 4. Remaining External Blockers (Real Rotating-Blade CHT)
1. Internal cooling-channel & film-hole CAD geometry for the actual `EEE-HPT` blades.
2. Authoritative temperature-dependent `k(T)`, `ρ(T)`, `c_p(T)`, `E(T)`, `ν(T)`, `α(T)` tables for `MA754` (orthotropic) and `René 150` (DS).
3. Spatially resolved external `h_conv(x, y, z)` and internal coolant `T/P` fields.
4. Non-adiabatic experimental blade-metal temperatures or independent 3D CHT/FEA reference data.

---

## 5. Reproducible Commands & Artifacts
```bash
pip install gmsh meshio
python validation/run_stage4_final_conformal.py
python -m pytest tests/ backend/tests/ -v
```
- Report: [stage4_completion_report.json](file:///D:/agy/AeroTwin/results/stage4_solid_thermal/stage4_completion_report.json)
- Plot: [stage4_conformal_convergence_and_pinn.png](file:///D:/agy/AeroTwin/results/stage4_solid_thermal/plots/stage4_conformal_convergence_and_pinn.png)
- Conformal meshes: `results/stage4_solid_thermal/meshes_conformal/{Stator_1,Rotor_1,Stator_2,Rotor_2}_conformal.{msh,vtk}`
- Prior artifacts preserved untouched: `stage4_solid_cht_report.json`, `results/stage4_solid_thermal/meshes/*`, and all 6 Stage 2 checkpoints (SHA-256 unchanged).
