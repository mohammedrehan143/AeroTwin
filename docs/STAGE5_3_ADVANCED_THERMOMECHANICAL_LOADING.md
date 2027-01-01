# AeroTwin — Stage 5.3: Advanced Thermo-Mechanical Loading

> **Implementation & Analytical Benchmark Verdict: `PASS`** | **Real Rotating-Blade Structural Validation Verdict: `BLOCKED`**
>
> Stage 5.3 extends the Stage 5.2 conformal-mesh P1 thermoelastic FEM pipeline with **centrifugal rotational body forces**, **exterior-only boundary surface pressure tractions**, and **temperature-dependent isotropic material tables** (`E(T)`, `ν(T)`, `α(T)`, `ρ(T)`), while preserving all Stage 5 and Stage 5.2 APIs and artifacts untouched. All **61/61 backend tests pass**. Real NASA `EEE-HPT` structural stress validation remains **BLOCKED** pending traceable alloy property tables (`MA754` orthotropic, `René 150` temperature-dependent DS), verified operating loads/mounts, internal cooling-channel CAD, and independent turbine FEA/experimental reference data.

---

## 1. Files Created & Modified

| File | Change |
|---|---|
| `backend/app/physics/structural_mechanics.py` | Extended with `TemperatureDependentIsotropicMaterial` (strictly validated piecewise-linear tables for `E(T)`, `ν(T)`, `α(T)`, `ρ(T)`, exact integrated thermal strain, `extrapolation_policy="raise"` default, and explicit `MA754` guard prohibiting `is_validated_alloy_data=True` as isotropic). Existing `IsotropicMaterial` and helpers unchanged. |
| `backend/app/physics/structural_loads.py` | **New.** Implements `CentrifugalLoadSpec`, `compute_centrifugal_acceleration`, `assemble_centrifugal_nodal_forces` (exact linear-tet polynomial integration for constant/element/nodal density), `PressureLoadSpec`, `extract_outward_boundary_triangles` (excludes internal faces, verifies outward normals), `select_boundary_faces`, and `assemble_pressure_nodal_forces`. |
| `backend/app/physics/structural_fem.py` | Extended `solve_thermoelastic_tetra_fem`, `compute_element_force_decomposition`, `summarize_fem_result`, and `solve_thermoelastic_mesh` to accept `MaterialModel` (`IsotropicMaterial \| TemperatureDependentIsotropicMaterial`) plus optional `centrifugal_load` and `pressure_load`. Fully backwards-compatible. |
| `backend/app/physics/structural_validation.py` | Added independent closed-form analytical benchmarks: `run_centrifugal_bar_refinement_study`, `run_pressure_validation_benchmarks` (hydrostatic & one-sided compression), and `run_temperature_dependent_material_benchmark`. |
| `backend/tests/test_stage5_3_thermomechanical.py` | **New.** 6 comprehensive test functions covering centrifugal forces, spinning-bar analytical convergence, exterior-only pressure integration & analytical benchmarks, T-dependent material interpolation & guards, Stage 4 blade linear superposition, and invalid input rejection. |
| `validation/run_stage5_3_thermomechanical.py` | **New.** Runs all 4 load cases across all 4 conformal Stage 4 blade meshes, a synthetic `Rotor_1` T-dependent material demo, analytical benchmarks, and SHA-256 preservation checks for Stage 4 & Stage 5.2 artifacts. |
| `results/stage5_3_thermomechanical/` | Generated `load_case_results.json`, `validation_and_convergence_report.json`, `plots/stage5_3_validation_and_load_cases.png`, and `fields/<blade>_<load_case>.npz`. |

---

## 2. Mathematical Models & Assumptions

1. **Centrifugal body force:** For angular velocity `ω` [rad/s], unit rotation axis `â`, and axis origin `x₀`:
   - `r_⊥(x) = (x − x₀) − ((x − x₀)·â) â`
   - `a_c(x) = ω² r_⊥(x)` [m/s²]
   - Exact consistent P1 tetrahedral assembly:
     - Constant/element density `ρ_e`: `f_{e,a} = (ρ_e V_e / 20) (a_a + Σ_b a_b)`.
     - Nodal-varying density `ρ_b`: exact symmetric simplex integral `∫ N_a N_b N_c dV = (V_e / 120) W_{abc}`.
2. **Surface pressure traction:**
   - Identifies **strictly exterior** boundary triangles (faces belonging to **exactly 1** tetrahedron; shared internal faces with count 2 are skipped; count > 2 raises `ValueError`).
   - Orients every boundary normal outward away from the owning tetrahedron's opposite interior vertex and verifies consistency via the **Gauss divergence theorem** (`∑ A_f (c_f · n_f) / 3 ≈ V`).
   - Uniform pressure traction `t = s p n_out` (`s = −1` for `inward_normal`, `+1` for `outward_normal`) distributes `(A_f / 3) t` to each face node.
3. **Temperature-dependent isotropic elasticity:**
   - Piecewise-linear interpolation of user-supplied tables for `E(T)`, `ν(T)`, `α(T)`, and `ρ(T)` evaluated at element mean temperature `T_e`.
   - Thermal eigenstrain uses the **exact piecewise-linear integral** `ε_th(T_e) = ∫_{T_ref}^{T_e} α(τ) dτ` (reduces identically to `α (T_e − T_ref)` when `α` is constant).
   - Default `extrapolation_policy = "raise"` prevents silent extrapolation beyond table bounds.

---

## 3. Independent Analytical Validation & Convergence (`results/stage5_3_thermomechanical/validation_and_convergence_report.json`)

### A. Exact 3D Spinning Bar Under Centrifugal Body Force (`ν = 0`, `ω = 500 rad/s`, `ρ = 8000 kg/m³`, `R_0 = 0.30 m`, `L = 0.10 m`, `W = H = 0.02 m`, Gmsh 4.1 ASCII round-trip)

Exact closed-form solution: `u_x(x) = (ρω² / 2E)(R_out²(x − R_0) − (x³ − R_0³)/3)`, `u_y(y) = (ρω² / 2E)((W/2)² y − y³/3)`, `σ_xx(x) = (ρω²/2)(R_out² − x²)`, `σ_yy(y) = (ρω²/2)((W/2)² − y²)`:

| Level (`nx×ny×nz`) | `h` [m] | Nodes / Tets | Total `F_x` Rel. Err | Cont. `u` Rel. L2 | Stress Rel. L2 | Rel. Eq. Residual |
|---|---:|---:|---:|---:|---:|---:|
| Coarse (`4×2×1`) | `0.03354` | `30 / 48` | `2.599e-16` | `1.458e-02` | `7.933e-02` | `1.057e-14` |
| Medium (`8×4×2`) | `0.01677` | `135 / 384` | `1.819e-15` | `3.842e-03` | `4.144e-02` | `6.176e-14` |
| Fine (`16×8×4`) | `0.00839` | `765 / 3,072` | `5.587e-15` | `1.016e-03` | `2.113e-02` | `3.312e-13` |

- Observed convergence orders (`coarse→med` / `med→fine`): continuous $L^2$ displacement **`1.924 / 1.919`**, stress **`0.937 / 0.971`**, von Mises **`0.932 / 0.970`**.
- Transverse net force residual: `3.55e-15` to `4.40e-14 N` (exact `F_x = 28,000.0 N`).

### B. Surface Pressure Traction Benchmarks (`p = 2.0 MPa`, Gmsh 2.2 ASCII round-trip, `4×2×2`)
- **Hydrostatic all-boundary:** closed-surface net force `1.798e-13 N` (rel. balance **`1.248e-17`**), divergence-theorem volume error **`4.235e-16`**, displacement rel. L2 error **`2.387e-15`**, stress rel. L2 error **`2.293e-15`**, max von Mises **`3.506e-09 Pa`**, rel. eq. residual **`1.165e-15`**.
- **One-sided end-face compression:** `internal_faces_loaded = 0`, exact net `F_x = −800.0 N` (`rel. err = 0.0`), displacement rel. L2 **`2.139e-15`**, stress rel. L2 **`2.659e-15`**, von Mises rel. L2 **`2.192e-15`**, rel. eq. residual **`8.855e-15`**.

### C. Temperature-Dependent Material Benchmark (Synthetic Linear Table, `T_ref = 300 K`, `T = 900 K`)
- Interpolated `E = 165.0 GPa`, `ν = 0.31`, `ρ = 8,050 kg/m³`, exact integrated `ε_th = 0.0078` (exact match).
- Fully constrained hydrostatic stress error: **`0.0 Pa`** (`0.000e+00` relative), max shear `0.0 Pa`, max von Mises `0.0 Pa`.
- Free-expansion max displacement error: **`3.736e-19 m`**, max von Mises **`1.588e-06 Pa`**, rel. eq. residual **`1.643e-16`**.

---

## 4. Four-Blade Illustrative Load-Case Results (`results/stage5_3_thermomechanical/load_case_results.json`)

> **CRITICAL DISCLAIMER:** All parameters below are **explicit synthetic verification inputs** (`E = 200 GPa`, `ν = 0.30`, `α = 12e-6 /K`, `ρ = 8,000 kg/m³`, rotor `ω = 500 rad/s`, stator `ω = 0 rad/s`, inward airfoil pressure `p = 100 kPa`, bottom 5% hub clamp, Stage 4 Scenario 3 illustrative radial `T = 870.15 → 1490.0 K`, `T_ref = 300 K`). They are **NOT** verified `MA754`/`René 150` properties, **NOT** NASA operating RPMs or CFD pressures, and **NOT** NASA adiabatic CFD temperatures.

| Blade Row | Case | Max `‖u‖` [mm] | Max / Avg von Mises [MPa] | Rel. Eq. Residual | Key Load Metadata |
|---|---|---:|---:|---:|---|
| `Stator_1` | Thermal / Centr. / Press. / Comb. | `0.6594 / 0 / 3.37e-5 / 0.6594` | `5796.2 / 0 / 0.27 / 5796.0` (avg `489.5 / 0 / 0.10 / 489.6`) | `≤ 1.75e-14` | `ω = 0 rad/s`, `1,717/1,988` faces |
| `Rotor_1` | Thermal / Centr. / Press. / Comb. | `0.5254 / 0.00291 / 1.40e-5 / 0.5277` | `3318.3 / 40.86 / 0.18 / 3332.4` (avg `377.7 / 13.20 / 0.09 / 380.7`) | `≤ 9.24e-14` | `ω = 500 rad/s`, `F_c = 6,025.85 N`, `998/1,118` faces |
| `Stator_2` | Thermal / Centr. / Press. / Comb. | `0.8577 / 0 / 1.73e-4 / 0.8577` | `6772.8 / 0 / 0.86 / 6772.0` (avg `373.1 / 0 / 0.12 / 373.1`) | `≤ 1.13e-13` | `ω = 0 rad/s`, `2,596/2,938` faces |
| `Rotor_2` | Thermal / Centr. / Press. / Comb. | `0.7852 / 0.00850 / 2.51e-5 / 0.7922` | `4036.1 / 52.73 / 0.17 / 4036.1` (avg `275.2 / 21.27 / 0.08 / 280.0`) | `≤ 2.31e-13` | `ω = 500 rad/s`, `F_c = 9,589.44 N`, `1,668/1,784` faces |

- **Linear superposition verification** (`combined` vs `thermal + centrifugal + pressure`):
  - `Stator_1`: `u = 4.948e-14`, `σ = 2.739e-14`
  - `Rotor_1`: `u = 2.274e-14`, `σ = 1.733e-14`
  - `Stator_2`: `u = 2.709e-14`, `σ = 2.196e-14`
  - `Rotor_2`: `u = 1.326e-13`, `σ = 2.374e-14`
- **Closed-surface hydrostatic check** on all four conformal blade meshes: relative force balance **`1.11e-17` to `4.66e-17`**, Gauss divergence-theorem volume error **`2.43e-15` to `3.81e-15`**, `internal_faces_loaded = 0`.
- **Synthetic `Rotor_1` temperature-dependent demo** (automatic `ρ(T)` centrifugal coupling, `is_validated_alloy_data = False`): `max ‖u‖ = 0.5707 mm`, `max / avg von Mises = 2,873.1 / 326.4 MPa`, rel. eq. residual **`4.060e-15`**.
- **Protected Stage 4 & Stage 5.2 artifacts:** SHA-256 unchanged (`True`).

Summary plot: [stage5_3_validation_and_load_cases.png](file:///D:/agy/AeroTwin/results/stage5_3_thermomechanical/plots/stage5_3_validation_and_load_cases.png)

---

## 5. Scientific Limitations

1. **No verified `René 150` or `MA754` property tables:** Neither alloy's traceable temperature-dependent data are built into the repo; synthetic tables are used strictly for code verification.
2. **`MA754` (`Stator_1`) requires an orthotropic model:** The solver enforces a guard preventing `MA754` from being marked as validated isotropic material data.
3. **No verified NASA operating loads or mounts:** Rotor angular velocity (`500 rad/s`), airfoil pressure (`100 kPa`), and bottom-5% hub clamp are synthetic test inputs; real aerodynamic pressure mapping, fir-tree root compliance, shroud contact, and cooling-channel geometry remain absent.
4. **Strict separation of thermal scenarios:** NASA adiabatic CFD temperatures (`WallTemperature = 0`) are never mixed with the illustrative non-adiabatic radial temperature benchmark.
5. **P1 tetrahedral shear locking:** As quantified in Stage 5.2 (`docs/STAGE5_2_MESH_INTEGRATION.md`), constant-strain P1 tetrahedra exhibit parasitic shear locking in slender bending (`L/W = 5`). Quadratic `TET10` (P2) elements and nonlinear/plasticity/creep formulations are required for realistic turbine-blade stress and life predictions.
6. **Note on superposition:** Exact superposition applies only when `E`, `ν` are constant (same assembled stiffness matrix `K`). With temperature-dependent `E(T), ν(T)`, thermal + mechanical loads are linear only at a fixed temperature field `T(x)`.

---

## 6. Verification & Reproducibility Commands

```powershell
$env:PYTHONPATH = "backend"
python -m pytest backend/tests/ -v
python validation/run_stage5_3_thermomechanical.py
```

Latest test result: **`61 passed in 28.85s`**.
