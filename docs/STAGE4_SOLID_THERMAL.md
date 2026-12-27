# AeroTwin — Stage 4: 3D Solid Thermal Modelling & Conjugate Heat Transfer (Gap-Closure Report)

> **Overall Stage 4 Verdict: PARTIAL** *(Significant real engineering and archival gaps closed — exact shell-winding bug repaired, 4 positive-Jacobian 3D tetrahedral `.vtk` blade meshes generated & exported, authoritative `NASA-CR-167955` alloy identities & cooling design BCs extracted directly from `EEE_Files.zip`, nonlinear `k(T)` / 3D Robin BC / 2-way `400:1` CHT benchmarks passed. **Still BLOCKED** for real rotating `EEE-HPT` solid-blade CHT validation due to missing constrained Gmsh/TetGen CDT mesher + internal cooling CAD, missing full temperature-dependent alloy property tables for `MA754`/`René 150`, missing spatial `h_conv(x,y,z)`, and missing non-adiabatic experimental/FEA reference fields.)*

---

## 1. Major Discoveries & Fixes in This Gap-Closure Pass

### 1.1 Closed-Shell Winding Bug Repaired (`src/geometry/solid_blade_mesh.py`)
Auditing half-edge orientation revealed **exactly 96 inverted hub/tip cap triangles per blade row** (`boundary_edges = 0`, `nonmanifold_edges = 0`, but `inconsistent_half_edges = 96`), which caused the divergence-theorem signed-volume integral to under-report real enclosed blade volume by **~66% (3× error)**.

Implementing BFS half-edge consistent orientation (`_orient_manifold_consistently`) reduced `inconsistent_half_edges` from **`96 → 0`** on all four rows and brought signed volume into direct agreement with orientation-independent Monte Carlo ray-casting and volumetric tetrahedralization:

| Blade Row | Prior (Buggy) Vol [mm³] | **Repaired Exact Shell Vol [mm³]** | **Delaunay Tet Vol [mm³]** | Vol Error | Flipped Caps Fixed | Inconsistent Half-Edges |
|---|---:|---:|---:|---:|---:|---:|
| **`Stator_1`** | ~~7,415.6~~ | **`21,823.0`** | **`21,867.1`** | `+0.20%` | `96` | **`0`** |
| **`Rotor_1`** | ~~3,086.5~~ | **`9,161.1`** | **`9,191.1`** | `+0.33%` | `96` | **`0`** |
| **`Stator_2`** | ~~11,044.2~~ | **`36,900.8`** | **`37,336.4`** | `+1.18%` | `96` | **`0`** |
| **`Rotor_2`** | ~~4,806.8~~ | **`14,518.4`** | **`14,563.4`** | `+0.31%` | `96` | **`0`** |

### 1.2 Authoritative `NASA-CR-167955` Alloy Identities & Operating BCs (`src/physics/material_properties.py`)
Extracting embedded text from **`EEE_Files.zip/NASA_reports/NASA-CR-167955_EEE_HPT_GE_1982.pdf`** (194 pages) and `EEE-HPT-2_Stage.zip/ads_results/blade0..3.agf` revealed the **exact verified alloys** for all four blade rows:

| Component | Verified Alloy | Processing / Isotropy | Source Citation |
|---|---|---|---|
| **`Stator_1`** (46 vanes) | **MA754** *(bands: MAR-M-509)* | Extruded ODS Ni-Cr-Y₂O₃ (**orthotropic**) | `NASA-CR-167955`, Table XVI p.102, Sec. 5.2.2.3 p.171, Fig.101 p.174 |
| **`Rotor_1`** (76 blades) | **René 150** | Cast, Directionally Solidified (C, DS) | `NASA-CR-167955`, Table XVI p.102, Sec. 5.1.2 p.103, Fig.81 p.146 |
| **`Stator_2`** (48 vanes) | **René 150** *(bands: René 80)* | Cast DS airfoils brazed to René 80 bands | `NASA-CR-167955`, Fig.102 p.175 |
| **`Rotor_2`** (70 blades) | **René 150** | Cast, Directionally Solidified (C, DS) | `NASA-CR-167955`, Table XVI p.102, Sec. 5.2.1.10 p.147 |
| **Stage 1 Shroud TBC** | **Zirconia/Y₂O₃** on René 77 | Plasma-sprayed (`1.02 mm`), **`k = 1.04 W/(m·°C)`** | `NASA-CR-167955`, Sec. 3.2.3 p.58 |

**Verified Operating & Thermal BCs:**
- **ADS CFD simulation (`blade0..3.agf`):** `PTIN = 1,257,514 Pa`, `TTIN = 1,587 K`, `PSOT = 230,300 Pa`, `gamma = 1.30`, Rotors `12,400 RPM`, Stators `0 RPM`, **`TWAL = 0.0` (adiabatic wall — zero wall heat flux)**.
- **`NASA-CR-167955` Table VIII (p. 36, Sea-Level Takeoff):**
  - Max `T_coolant` (50 °C day): `P_g = 2.66 MPa`, `T_coolant = 597 °C (870.15 K)`, `T41 cycle = 1343 °C (1616.15 K)`, `T41 design = 1421 °C (1694.15 K)`, `13,287 rpm`, `W_cool+leak = 18.87% W25`.
  - Max `P_gas` (30 °C day): `P_g = 3.08 MPa`, `T_coolant = 583 °C (856.15 K)`, `13,179 rpm`.
  - Stage 1 blade hot-day takeoff (`p. 54`): LE coating `1084 °C`, TE coating `1072 °C`, pitch-line bulk `953 °C`, cooling flow `3.3% W25`, dovetail cooling pressure ratio `1.35`.

> **Important Provenance Note:** Full temperature-dependent `k(T)`, `rho(T)`, `cp(T)`, `E(T)`, `nu(T)`, and `alpha(T)` tables for `MA754` and `René 150` are **not** included in `NASA-CR-167955`. Illustrative curves used for unit/PINN verification are strictly tagged `illustrative_benchmark_assumption_NOT_nasa_alloy_table`.

---

## 2. Volumetric Tetrahedral Meshes (`src/geometry/volumetric_mesh.py`)

**Meshing environment audit:** `gmsh`, `meshio`, `trimesh`, `pyvista`, `tetgen`, and `vtk` are **not installed** in the local Python environment. For constrained boundary-layer/CDT meshing in future work:
```bash
pip install gmsh meshio pyvista
```

Using installed `scipy.spatial.Delaunay` with ray-cast interior parity filtering, genuine **4-node 3D tetrahedral meshes** (`VTK_TETRA`, cell type `10`, SI metres) were generated and exported under `results/stage4_solid_thermal/meshes/`:

| Blade Row | Tets | Vol [mm³] | Vol Err | Orphan Nodes | Inverted Tets | Open Edges | Non-Manifold Pinch Edges | Orig. Face Match | VTK File |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Stator_1`** | `5,453` | `21,867.1` | `+0.20%` | `0` | `0` | `0` | `11` | `57.2%` | `Stator_1_tet.vtk` (`179.0 KB`) |
| **`Rotor_1`** | `5,311` | `9,191.1` | `+0.33%` | `0` | `0` | `0` | `35` | `34.7%` | `Rotor_1_tet.vtk` (`175.6 KB`) |
| **`Stator_2`** | `5,167` | `37,336.4` | `+1.18%` | `0` | `0` | `0` | `71` | `44.1%` | `Stator_2_tet.vtk` (`172.7 KB`) |
| **`Rotor_2`** | `5,381` | `14,563.4` | `+0.31%` | `0` | `0` | `0` | `47` | `29.8%` | `Rotor_2_tet.vtk` (`177.3 KB`) |

**Scientific honesty on mesh flags:** Every mesh has `is_positive_closed_tet_complex = True` (zero orphan nodes, zero inverted/zero-volume tets, zero open edges, exact VTK roundtrip), while `is_valid_volumetric_mesh = False` because unconstrained parity-filtered Delaunay creates **`11–71` non-manifold pinch edges** along concave airfoil curvature (and does not preserve 100% of original triangles 1:1). A constrained Delaunay/advancing-front mesher (`Gmsh` / `TetGen`) plus internal cooling-channel CAD is required for production CFD/FEA CHT.

### `Rotor_1` Volumetric Mesh-Refinement Convergence
| `n_interior_target` | Elements | Mean Edge Length `h` [mm] | Volume Error [%] | Mean-Ratio Quality `q_mean` | Inverted Tets |
|---:|---:|---:|---:|---:|---:|
| `100` | `3,296` | `3.431` | `+0.485%` | `0.4053` | `0` |
| `300` | `4,635` | `3.136` | `+0.316%` | `0.4531` | `0` |
| `600` | `6,611` | `2.821` | `+0.309%` | `0.4913` | `0` |

Refinement monotonically reduces `h`, decreases volume error, and raises mean element quality from **`0.4053 → 0.4913`**.

---

## 3. Analytical & Numerical Benchmarks

| Benchmark | Provenance | Result |
|---|---|---|
| Nonlinear `k_s(T)` conduction exact solution | `exact_nonlinear_k_of_T_analytical_solution` | **`max \|residual\| = 5.821e-18`** |
| Well-posed 3D solid conduction + convective Robin BC + adiabatic lateral walls (Adam + L-BFGS) | `analytical_robin_bc_benchmark_NOT_NASA_data` | **`MAE = 0.228 K`**, **`RMSE = 0.318 K`** (353 K span) |
| Two-way `400:1` stiff composite-slab CHT (`k_s/k_f = 400`) | `analytical_composite_slab_benchmark_NOT_NASA_solid_data` | **`ΔT_int = 0.628 K`**, `fluid MAE = 1.027 K`, `solid MAE = 0.103 K` |
| `Rotor_1` real tet-mesh 3D PINN consistency test | `illustrative_benchmark_BC_on_real_Rotor_1_tet_mesh_NOT_validated_blade_temp` | Finite interior `T ∈ [1055.15, 1490.07] K`, boundary MAE `64.16 K` *(illustrative only)* |

---

## 4. Scientific Classification & Remaining Blockers

1. **Implemented and tested:** BFS winding repair (`96 → 0` inconsistent half-edges), 3D tetrahedral mesh generator/validator/VTK I/O, NASA CR-167955 alloy & BC provenance registry, differentiable `TabulatedMaterialModel` (NumPy & PyTorch), `SolidBladeThermalPINN`, variable `k_s(T)`, convective Robin BC, and two-way CHT interface loss.
2. **Validated via analytical / numerical benchmarks:** Exact nonlinear `k(T)` residual (`5.8e-18`), well-posed 3D Robin BC PINN (`MAE 0.228 K`), `400:1` two-way CHT slab (`ΔT_int 0.628 K`), and `Rotor_1` tet refinement convergence.
3. **Validated using real NASA data:** Repaired watertight 2-manifold blade shells & exact volumes for all 4 `EEE-HPT` rows; verified alloy identities & zirconia TBC `k = 1.04 W/(m·°C)` from `NASA-CR-167955`; verified ADS CFD operating BCs & CR-167955 takeoff design BCs.
4. **Blocked by missing external data / tools:** Constrained manifold CDT mesh + internal cooling-channel CAD (`gmsh`/`tetgen` not installed); full temperature-dependent property tables for `MA754` (orthotropic) and `René 150` (DS); spatially resolved `h_conv(x,y,z)` and film-hole CAD; experimental non-adiabatic blade temperatures or independent 3D CHT/FEA reference.

---

## 5. Reproducible Commands & Artifacts
```bash
python validation/run_stage4_gap_closure.py
python -m pytest tests/ backend/tests/ -v
```
- Report: [stage4_completion_report.json](file:///D:/agy/AeroTwin/results/stage4_solid_thermal/stage4_completion_report.json)
- Plot: [stage4_mesh_and_cht_validation.png](file:///D:/agy/AeroTwin/results/stage4_solid_thermal/plots/stage4_mesh_and_cht_validation.png)
- Meshes: `results/stage4_solid_thermal/meshes/{Stator_1,Rotor_1,Stator_2,Rotor_2}_tet.vtk`
- **All 6 Stage 2 checkpoints verified SHA-256 unchanged.**
