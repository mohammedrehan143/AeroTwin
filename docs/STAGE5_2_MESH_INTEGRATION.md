# AeroTwin — Stage 5.2: Structural Mesh Integration & Validation

> **Integration & Analytical Benchmark Verdict: `PASS`** | **Real Rotating-Blade Structural Validation Verdict: `BLOCKED`**
>
> All four Stage 4 conformal Gmsh tetrahedral blade meshes (`Stator_1`, `Rotor_1`, `Stator_2`, `Rotor_2`) load cleanly in SI metres with zero orphan, zero invalid, zero duplicate-node, zero degenerate, zero inverted, and zero open/non-manifold boundary elements. The connected P1 thermoelastic FEM solver (`backend/app/physics/structural_fem.py`) passes **55/55 backend tests** and independent closed-form analytical benchmarks (`~3.4e-15` relative error on uniaxial tension, exact `2.000` / `1.000` convergence orders on the linear-gradient thermoelastic bar, and accelerating shear-locking-limited convergence on slender Saint-Venant pure bending). Real NASA `EEE-HPT` structural stress validation remains **BLOCKED** by missing orthotropic/temperature-dependent alloy property tables, internal cooling-channel CAD, verified mount/contact BCs, centrifugal/pressure load fields, and independent turbine FEA/experimental reference data.

---

## 1. Files Implemented

| File | Role |
|---|---|
| `backend/app/geometry/__init__.py` | Package initialization for geometry/mesh readers. |
| `backend/app/geometry/gmsh_reader.py` | Pure-Python strict Gmsh `.msh` tetrahedral mesh reader & validator (ASCII 2.x, ASCII 4.1, and validated binary 2.x). Zero-based connectivity mapping, SI unit conversion (`m`, `mm`, `cm`, `in`), `$NodeData` (`is_boundary_node`) parsing, full orientation/volume/topology validation, and zero silent discarding or flipping of invalid elements. |
| `backend/app/physics/structural_fem.py` | Additive mesh-FEM integration (`StructuralSummary`, `MeshThermoelasticSimulationResult`, `build_plane_fixed_dofs`, `build_radial_band_fixed_dofs`, `compute_element_force_decomposition`, `compute_element_internal_forces`, `summarize_fem_result`, `solve_thermoelastic_mesh`) preserving existing Stage 5 `ThermoelasticFEMResult` and `solve_thermoelastic_tetra_fem` unchanged. |
| `backend/app/physics/structural_validation.py` | Independent closed-form 3D continuum elasticity/thermoelasticity benchmarks (zero FEM reuse as reference), Kuhn 6-tet-per-hex prism generator, ASCII Gmsh 2.2/4.1 serializer, verified 4×4×4 Duffy Gauss-Legendre tet quadrature (exact through degree 5), and coarse/medium/fine refinement study runners. |
| `backend/tests/test_gmsh_reader.py` | 12 tests covering ASCII 2.2/4.1 parsing, sparse zero-based indexing, unit conversion, degenerate/inverted/invalid-connectivity/malformed/unsupported rejection, real `gmsh 5.0.0` ASCII 4.1 round-trip, all four Stage 4 blade meshes, blade FEM integration, analytical patch test, and mesh refinement. |
| `validation/run_stage5_2_mesh_integration.py` | Reproducible Stage 5.2 validation & artifact generator writing `results/stage5_structural/` while asserting Stage 4 mesh SHA-256 invariance. |

---

## 2. Coordinate Systems, Units & Gmsh Format Note

- **Global coordinate system:** NASA `EEE-HPT` assembly Cartesian coordinates in **SI metres (`m`)**, where `x` is the axial direction and radial span is `r = sqrt(y^2 + z^2)`.
- **Signed-volume orientation convention:** `V_s = dot(p1 - p0, cross(p2 - p0, p3 - p0)) / 6.0`, which matches `det([1, p]) / 6.0` in `structural_fem.py`.
- **Stage 4 `.msh` binary format discovery:** Although `gmsh_reader.py` fully parses ASCII Gmsh 2.x (`2.x 0 8`) and ASCII Gmsh 4.1 (`4.1 0 8`), the existing Stage 4 conformal meshes in `results/stage4_solid_thermal/meshes_conformal/` were exported by `meshio.write(..., file_format="gmsh22")` in **binary Gmsh 2.2 (`2.2 1 8`)**. Because Stage 4 artifacts must not be overwritten, `gmsh_reader.py` supports binary Gmsh 2.x when `allow_binary_v2=True` with strict endianness (`int32 == 1`), `data_size == 8`, and exact payload-length checks. Passing `allow_binary_v2=False` rejects binary files explicitly; binary Gmsh 4.x and unsupported versions (e.g., `1.x`, `3.x`) are always rejected.
- **Zero silent repairs:** Invalid indices, duplicate nodes inside a tetrahedron, degenerate elements (`|V_s| <= 1e-18 m^3`), negatively oriented elements, non-finite coordinates, and non-tetrahedral element types (`etype != 4`) raise `ValueError` rather than being dropped or flipped.

---

## 3. Four-Blade Conformal Mesh Validation (`results/stage5_structural/mesh_validation_report.json`)

All four existing Stage 4 `.msh` files passed with `is_valid = True`, `orphan_nodes = 0`, `invalid_index_elements = 0`, `duplicate_node_elements = 0`, `negative_volume_elements = 0`, `degenerate_elements = 0`, `boundary_open_edges = 0`, `boundary_nonmanifold_edges = 0`, and exact `is_boundary_node` `$NodeData` agreement:

| Blade Row | Format | Nodes | Tets | Orphan / Inv / Deg | Open / Non-Manifold Edges | Volume [m³] | Mean-Ratio `q_min / q_mean` | Aspect Ratio `mean / max` | SHA-256 Prefix (Unchanged) |
|---|---|---:|---:|---|---|---:|---|---|---|
| `Stator_1` | Gmsh `2.2` bin | `1,237` | `4,314` | `0 / 0 / 0` | `0 / 0` | `2.045001e-05` | `0.364 / 0.801` | `1.597 / 4.262` | `8ae8f8817feff97d` |
| `Rotor_1` | Gmsh `2.2` bin | `626` | `1,947` | `0 / 0 / 0` | `0 / 0` | `8.745919e-06` | `0.315 / 0.798` | `1.601 / 5.638` | `81193508c66617de` |
| `Stator_2` | Gmsh `2.2` bin | `1,929` | `7,090` | `0 / 0 / 0` | `0 / 0` | `3.629612e-05` | `0.377 / 0.800` | `1.604 / 4.152` | `172c774db2e19b57` |
| `Rotor_2` | Gmsh `2.2` bin | `988` | `3,065` | `0 / 0 / 0` | `0 / 0` | `1.392446e-05` | `0.373 / 0.795` | `1.612 / 3.845` | `d09414097444cc95` |

---

## 4. Blade Structural FEM Integration Results (`results/stage5_structural/blade_structural_results.json`)

> **CRITICAL DISCLAIMER:** The values below are **integration-verification outputs ONLY** using an explicit **synthetic isotropic test fixture** (`E = 200 GPa`, `nu = 0.30`, `alpha = 12e-6 /K`, `T_ref = 300 K`) — **NOT** verified `MA754` or `René 150` alloy properties, **NOT** verified turbine mount conditions, and **NOT** NASA adiabatic CFD temperatures (`WallTemperature = 0`). Full nodal/element arrays are saved in `results/stage5_structural/fields/<row>_illustrative_hub_clamp.npz`.

### A. Free-Expansion Sanity Check (Uniform `T = 500 K`, `T_ref = 300 K`, 3-node exact thermal anchor)

| Blade Row | Max `‖u − u_exact‖` [m] | Max von Mises [Pa] | Free-DOF Residual [N] | Indep. Internal-Force Residual [N] |
|---|---:|---:|---:|---:|
| `Stator_1` | `1.068e-16` | `9.555e-04` | `3.139e-09` | `3.216e-09` |
| `Rotor_1` | `3.986e-17` | `2.934e-04` | `1.212e-09` | `1.269e-09` |
| `Stator_2` | `1.387e-17` | `3.169e-04` | `5.291e-09` | `5.191e-09` |
| `Rotor_2` | `2.885e-17` | `2.655e-04` | `2.051e-09` | `2.052e-09` |

*(Zero spurious thermal stress to `< 1 mPa` against a `~1e9 Pa` constrained thermal-stress scale.)*

### B. Illustrative Hub-Band Clamp (`bottom 5% radial span`, `u = 0`) + Stage 4 Scenario 3 Radial `T` (`870.15 → 1490.0 K`, `T_ref = 300 K`)

| Blade Row | Constrained Nodes (DOFs) | Max / Avg `‖u‖` [mm] | Max `\|σ_normal\|` / Avg [MPa] | Max `\|τ_shear\|` / Avg [MPa] | Max / Avg / Vol-Wt von Mises [MPa] | Rel. Eq. Residual |
|---|---:|---:|---:|---:|---:|---:|
| `Stator_1` | `108 (324)` | `0.659 / 0.277` | `4,881.8 / 236.1` | `2,320.0 / 104.0` | `5,796.2 / 489.5 / 452.7` | `6.510e-15` |
| `Rotor_1` | `54 (162)` | `0.525 / 0.234` | `4,361.3 / 204.7` | `1,497.4 / 74.9` | `3,318.3 / 377.7 / 344.5` | `4.439e-15` |
| `Stator_2` | `156 (468)` | `0.858 / 0.358` | `6,776.8 / 253.3` | `2,675.4 / 77.4` | `6,772.8 / 373.1 / 337.0` | `1.005e-14` |
| `Rotor_2` | `90 (270)` | `0.785 / 0.333` | `5,546.7 / 281.2` | `1,480.3 / 59.8` | `4,036.1 / 275.2 / 257.7` | `5.975e-15` |

*High peak stress values (`3.3–6.8 GPa`) arise directly from the unphysical rigid hub-band clamp combined with a constant `E = 200 GPa` linear-elastic model and large uniform-reference `ΔT = 570–1,190 K` (without stress-free manufacturing temperature, fillet radii, plasticity, or compliant fir-tree mounts). They demonstrate solver equilibrium (`~1e-14` relative residual), NOT actual blade stress limits.*

---

## 5. Independent Analytical Validation & Mesh-Refinement Study

All reference solutions are closed-form 3D continuum elasticity/thermoelasticity formulas (`structural_validation.py`) with **zero reuse of the FEM solver as the reference**. Relative equilibrium residual normalizes `‖(f_int − f_ext)_free‖` by the physical driving-force scale `max(‖f_ext_free + f_th_free‖, ‖f_ext_free‖, ‖f_th_free‖, ‖f_int_free + f_th_free‖)` so pure thermal-load cases (`f_ext = 0`) are normalized accurately.

### A. Uniaxial Tension Patch Test (Constant Stress, `σ_0 = 100 MPa`, Gmsh 2.2 ASCII round-trip, `5×1×1`)
- Analytical max `‖u‖`: `5.017968e-05 m` | FEM max `‖u‖`: `5.017968e-05 m` | **Rel. L2 error:** `3.387e-15`
- Analytical RMS `σ`: `100.000000 MPa` | FEM RMS `σ`: `100.000000 MPa` | **Rel. L2 error:** `3.603e-15`
- **von Mises rel. L2 error:** `3.393e-15`
- **Free-DOF residual:** `9.786e-11 N` | **Rel. eq. residual:** `5.980e-15`

### B. Thermoelastic Linear-Gradient Bar (Exact Quadratic `u_x(x)`, Linear `σ_yy(x)=σ_zz(x)`, Gmsh 4.1 ASCII round-trip)

Prism `0.10 × 0.02 × 0.02 m`, `T(x) = 300 + 200 (x/L) K`, laterally confined normal rollers (`u_x(0)=u_x(L)=0`, `u_y(y=0,W)=0`, `u_z(z=0,H)=0`):

| Level (`nx×ny×nz`) | `h` [m] | Nodes / Tets | Nodal `u` Rel. L2 | Cont. `u` Rel. L2 | Stress Rel. L2 | von Mises Rel. L2 | Rel. Eq. Residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coarse (`5×1×1`) | `0.03464` | `24 / 30` | `5.124e-16` | `4.000e-02` | `5.326e-02` | `1.429e-01` | `1.426e-15` |
| Medium (`10×2×2`) | `0.01732` | `99 / 240` | `7.450e-16` | `1.000e-02` | `2.662e-02` | `7.089e-02` | `6.607e-15` |
| Fine (`20×4×4`) | `0.00866` | `525 / 1,920` | `2.108e-14` | `2.500e-03` | `1.331e-02` | `3.538e-02` | `3.984e-14` |

- **Observed rates (`coarse→med` / `med→fine`):** continuous $L^2$ displacement **`2.0000 / 2.0000`**, stress **`1.0007 / 1.0002`**, von Mises **`1.0110 / 1.0027`**.
- **Note:** On uniform 1D meshes, P1 nodal displacements are **superconvergent** (`5e-16` to `2e-14` relative error across all levels), so continuous interior $L^2$ error (4×4×4 Duffy Gauss-Legendre rule, exact to degree 5) is used to measure the true `O(h²)` rate.

### C. Saint-Venant Pure Bending (Slender `L/W = 5`, `κ = 0.01 m⁻¹`, Gmsh 2.2 ASCII round-trip)

| Level (`nx×ny×nz`) | `h` [m] | Nodes / Tets | Nodal `u` Rel. L2 | Cont. `u` Rel. L2 | Stress Rel. L2 | von Mises Rel. L2 | Rel. Eq. Residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coarse (`5×1×1`) | `0.03464` | `24 / 30` | `7.806e-01` | `7.791e-01` | `8.029e-01` | `5.853e-01` | `1.238e-14` |
| Medium (`10×2×2`) | `0.01732` | `99 / 240` | `4.932e-01` | `4.920e-01` | `6.983e-01` | `3.532e-01` | `8.690e-14` |
| Fine (`20×4×4`) | `0.00866` | `525 / 1,920` | `2.092e-01` | `2.087e-01` | `4.847e-01` | `2.173e-01` | `4.586e-13` |

- **Observed rates (`coarse→med` / `med→fine`):** continuous $L^2$ displacement **`0.663 / 1.237`**, stress **`0.201 / 0.527`**, von Mises **`0.729 / 0.701`**.
- **Engineering finding (P1 shear locking):** Constant-strain P1 tetrahedra exhibit well-known parasitic shear locking in slender bending (`L/W = 5`). Convergence accelerates monotonically with refinement (and approaches `1.66` on a `1:1:1` cube at `8×8×8` elements). Future turbine-blade bending accuracy will benefit from quadratic **P2 (`TET10`)** elements.

Convergence plot: [stage5_2_mesh_refinement_convergence.png](file:///D:/agy/AeroTwin/results/stage5_structural/plots/stage5_2_mesh_refinement_convergence.png)

---

## 6. Test Execution Summary

Command:
```powershell
$env:PYTHONPATH = "D:\agy\AeroTwin\backend"
python -m pytest backend/tests/ -v
```
Result: **`55 passed in 48.14s`** (all pre-existing backend API, analytics, geometry/sensor, PINN thermal, release-hardening, roadmap/WS, Stage 3 dashboard, and Stage 5 constitutive/FEM tests plus all 12 new `test_gmsh_reader.py` tests).

---

## 7. Scientific Limitations & Remaining Blockers

1. **No independent turbine structural validation data:** No experimental blade strain/displacement measurements or independent commercial 3D FEA reference fields are present in the repository.
2. **`MA754` (`Stator_1`) requires an orthotropic constitutive model:** The current solver implements constant-property isotropic linear elasticity only.
3. **`René 150` (`Rotor_1`, `Stator_2`, `Rotor_2`) requires traceable temperature-dependent data:** Full `E(T)`, `ν(T)`, `α(T)`, `ρ(T)`, and directional solidification (DS) orientation properties are absent from the NASA archives.
4. **No centrifugal, aerodynamic pressure, or mount/contact boundary conditions:** No verified turbine fir-tree root stiffness, shroud contact, gas-pressure traction mapping, or rotational body-force field is currently coupled.
5. **Separated thermal scenarios:** NASA `EEE-HPT` CFD surface temperatures (`WallTemperature = 0`, adiabatic) are strictly excluded from the illustrative Stage 4 Scenario 3 non-adiabatic radial temperature profile.
6. **P1 tetrahedral shear locking & rigid-clamp stress peaks:** Coarse P1 tetrahedra under-predict bending deflection (`20.9%` error on `20×4×4` slender pure bending) and produce steep stress concentrations at rigid boundary-condition discontinuities. Upgrading to `TET10` (P2) elements and non-linear/plasticity/creep models is needed for realistic blade life assessments.
7. **Binary Stage 4 `.msh` source files:** Preserved intact without modification; `gmsh_reader.py` supports ASCII 2.x/4.1 and validated binary 2.x.

---

## 8. Reproducibility Commands

```powershell
# Run full backend test suite (including Stage 5 & 5.2)
$env:PYTHONPATH = "backend"
python -m pytest backend/tests/ -v

# Regenerate all Stage 5.2 JSON reports, compressed NPZ fields, and convergence plot
python validation/run_stage5_2_mesh_integration.py
```

Generated artifacts under `results/stage5_structural/`:
- `mesh_validation_report.json`
- `blade_structural_results.json`
- `analytical_validation_report.json`
- `mesh_convergence_report.json`
- `plots/stage5_2_mesh_refinement_convergence.png`
- `fields/{Stator_1,Rotor_1,Stator_2,Rotor_2}_illustrative_hub_clamp.npz`
