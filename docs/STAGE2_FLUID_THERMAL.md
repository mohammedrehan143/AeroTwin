# AeroTwin Stage 2 — Physics-Informed Fluid and Thermal Modelling

> **Status: PARTIALLY COMPLETE** (Governing-equation engine, coupled `FluidThermalPINN` architecture, independent multi-component loss module, and analytical/synthetic verification are complete and passing. Training on **real NASA EEE-HPT volumetric flow** remains **blocked** on missing bulk velocity $\mathbf{u}$, interior fluid volume mesh, gas property tables, and inlet/outlet boundary conditions.)

---

## 1. Implemented Components

| File | Responsibility |
|---|---|
| [src/physics/fluid_thermal.py](file:///D:/agy/AeroTwin/src/physics/fluid_thermal.py) | `FluidProperties`, `ReferenceScales`, exact PyTorch autograd operators (`_grad`, `_spatial_laplacian`, `_divergence_3d`), `incompressible_residuals`, `compressible_residuals`, `adiabatic_wall_residual`, `LossWeights`, `FluidThermalPINNLoss`. |
| [src/models/fluid_thermal_pinn.py](file:///D:/agy/AeroTwin/src/models/fluid_thermal_pinn.py) | Versioned `FluidThermalPINN` (`(x, y, z, t) -> (u, v, w, p, T[, rho])`) with internal `[-1, 1]` scaling and exact physical chain-rule derivatives. Lives alongside `ThermalPINN v2` and Phase 9 models without modifying them. |
| [tests/test_stage2_fluid_thermal.py](file:///D:/agy/AeroTwin/tests/test_stage2_fluid_thermal.py) | Closed-form analytical PDE checks, parameter validation, synthetic CPU training sanity test, checkpoint round-trip check, and read-only NASA surface interface check. |

---

## 2. Governing Equations & Units (SI)

All physical inputs and outputs use SI units: $x, y, z$ [m], $t$ [s], $\mathbf{u}=(u,v,w)$ [m/s], $p$ [Pa], $T$ [K], $\rho$ [kg/m³], $\mu$ [Pa·s], $c_p, c_v, R_s$ [J/(kg·K)], $k$ [W/(m·K)], $Q$ [W/m³].

### A. Incompressible Regime (Analytical & Low-Mach Verification Only)
- **Continuity:** $\nabla \cdot \mathbf{u} = 0$, scaled by $U_{\text{ref}} / L_{\text{ref}}$.
- **Momentum:** $\rho(\partial_t \mathbf{u} + (\mathbf{u}\cdot\nabla)\mathbf{u}) + \nabla p - \mu\nabla^2\mathbf{u} - \rho\mathbf{g} = \mathbf{0}$, scaled by $\max(\rho_{\text{ref}} U_{\text{ref}}^2 / L_{\text{ref}},\, p_{\text{ref}} / L_{\text{ref}})$.
- **Energy:** $\rho c_p(\partial_t T + \mathbf{u}\cdot\nabla T) - k\nabla^2 T - Q = 0$, scaled by $\max(\rho_{\text{ref}} c_p U_{\text{ref}} T_{\text{ref}} / L_{\text{ref}},\, k T_{\text{ref}} / L_{\text{ref}}^2)$.

### B. Compressible Regime (Relevant to 7.65:1 Pressure-Ratio HPT Flow)
- **Continuity:** $\partial_t \rho + \nabla \cdot (\rho\mathbf{u}) = 0$, scaled by $\max(\rho_{\text{ref}} U_{\text{ref}}/L_{\text{ref}},\, \rho_{\text{ref}}/t_{\text{ref}})$.
- **Momentum (Stokes' hypothesis, bulk viscosity = 0):** $\rho(\partial_t \mathbf{u} + (\mathbf{u}\cdot\nabla)\mathbf{u}) + \nabla p - \nabla\cdot\boldsymbol{\tau} - \rho\mathbf{g} = \mathbf{0}$, with $\tau_{ij} = \mu(\partial_j u_i + \partial_i u_j) - \tfrac{2}{3}\mu(\nabla\cdot\mathbf{u})\delta_{ij}$.
- **Energy (viscous dissipation neglected):** $\rho c_v(\partial_t T + \mathbf{u}\cdot\nabla T) + p(\nabla\cdot\mathbf{u}) - k\nabla^2 T - Q = 0$.
- **Ideal-Gas EOS:** $p - \rho R_s T = 0$, scaled by $p_{\text{ref}}$.

### C. Multi-Component Loss (Logged Independently)
$$\mathcal{L}_{\text{total}} = \lambda_d \mathcal{L}_{\text{data}} + \lambda_c \mathcal{L}_{\text{continuity}} + \lambda_m \mathcal{L}_{\text{momentum}} + \lambda_e \mathcal{L}_{\text{energy}} + \lambda_{\text{eos}} \mathcal{L}_{\text{eos}} + \lambda_b \mathcal{L}_{\text{boundary}}$$

---

## 3. Data Provenance & Explicit Assumptions

- **Default gas properties** (`rho_ref=1.0`, `mu=1.8e-5`, `cp=1005.0`, `k=0.026`, `R_s=287.058`) are **configurable reference constants**, not measured NASA EEE-HPT combustion-gas property tables.
- **Analytical/synthetic benchmarks** (`Poiseuille`, `Taylor–Green vortex`, linear compressible expansion, synthetic CPU training sanity run) verify **mathematical correctness only**. They are **NOT** NASA CFD solutions or real sensor measurements.
- **Verified NASA EEE-HPT surface data limitations** (`data/processed/eee_hpt_airfoil_surface_clean.csv`, `20,992` rows):
  - `sol_time = [0.0]` (steady-state only)
  - `WallTemperature[K] = [0.0]` (adiabatic walls)
  - `WallVelocity-X/Y/Z[m/s] = [0.0]` on all rows (no bulk velocity field $\mathbf{u}$)
  - Pressure ratio `1259.28 / 164.51 = 7.65:1` (strongly compressible, turbulent, rotating flow)
  - Surface-only (no volumetric fluid interior points)

---

## 4. Verification Results

Executed command:
```powershell
python -m pytest tests/test_stage2_fluid_thermal.py -v
```
Result: **`6 passed in 8.35s`**
- `test_physical_parameter_validation` — **PASSED**
- `test_incompressible_poiseuille_and_linear_thermal_exact` — **PASSED** (`max |residual| < 1e-10`)
- `test_incompressible_taylor_green_vortex_transient_exact` — **PASSED** (`max |residual| < 1e-10`)
- `test_compressible_eos_and_conservation_manufactured_state` — **PASSED** (`max |residual| < 1e-11` / `< 1e-12`)
- `test_synthetic_analytical_pinn_training_and_checkpoint` — **PASSED** (total & boundary losses dropped `> 75%` over 120 Adam steps on CPU; exact checkpoint reload verified)
- `test_nasa_surface_boundary_interface_readonly` — **PASSED** (finite compressible PINN & `adiabatic_wall_residual` evaluation on real NASA surface coordinates and normals)

---

## 5. Missing Data Required to Fully Validate Stage 2 on NASA EEE-HPT

To transition Stage 2 from **Partially Complete** to **Complete** on real turbine flow, the following verified inputs are required:
1. Volumetric 3D fluid-passage mesh & CFD solution (`u, v, w, p, T, rho`).
2. Temperature-dependent combustion-gas properties ($\mu(T), c_p(T), k(T), R_s$).
3. Inlet total pressure/temperature/flow-angle and outlet static pressure boundary conditions.
4. Rotating-frame terms (Coriolis/centrifugal forces) and turbulence closure (e.g., RANS eddy viscosity $\mu_t$) for high-Re turbine passages.
