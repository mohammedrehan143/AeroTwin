# AeroTwin — Known Scientific & Technical Limitations

## 1. Scientific Scope of Live Surrogate Models

- **Surface gas-phase CFD only:** NASA `EEE-HPT-2_Stage.zip` provides steady-state (`sol_time = 0.0`), adiabatic-wall (`WallTemperature[K] = 0.0`) gas-phase surface `StaticTemperature[K]`. Live surrogates do **not** predict internal solid-blade metal temperature, transient heating, conjugate heat transfer (CHT), or actual rotating-blade stress.
- **`ThermalPINN v2` local accuracy limitation:** Global `R² = 0.979–0.981` reflects **`99.877%`** between-row variance across the four stages (`~422 K` drop). Per-row `R²` on held-out Track 1 coordinates is negative (`−3.80` to `−29.94`) due to `2.44×–5.25×` prediction over-dispersion (`58%–92%` of MSE is error variance) plus opposing row offsets. `ThermalPINN v2` must remain labelled **experimental**; **Phase 9 per-row models** are the primary validated predictors.
- **`Phase 7 Rotor_1` interpolation collapse:** `p7_bmA_interp_Rotor_1_mlp.pt` stopped at `best_epoch = 1` (`MAE = 14.94 K`, `R² = −7.14`), documented in `docs/WEEK4_SCIENTIFIC_VALIDATION.md`.

## 2. Sensor Integration Limitations

- **Zero rotating HPT blade-mounted sensors:** Real sensor data in AeroTwin comes strictly from NASA `Anemometry_data.zip` (`10,995` xT-probe observations on a **flat-plate film-cooling rig**, non-dimensional coordinates `X/D, Y/D, Z/D` and `theta`). It must never be displayed as measurements on the rotating `EEE-HPT` turbine blades.
- **Missing hardware metadata:** Per-point calibration uncertainties, real acquisition timestamps, and dimensional scaling constants (`D, Uinf, Tinf, Tcool`) are absent from the source ASCII files.

## 3. Solid Thermal, CHT & Structural FEM Limitations (Stages 4–5.3)

- **Missing alloy property tables:** Traceable temperature-dependent `k(T), ρ(T), c_p(T), E(T), ν(T), α(T)` tables for `MA754` and `René 150` are absent from the NASA archives.
- **`MA754` (`Stator_1`) requires orthotropic elasticity:** Current FEM supports isotropic elasticity only and explicitly guards against flagging `MA754` as validated isotropic data.
- **Missing real boundary conditions & CAD:** Internal cooling channels, film-hole CAD, compliant fir-tree root mounts, shroud contact, spatially mapped aerodynamic pressure tractions, and verified operating RPM loads are absent; Stage 5.2/5.3 blade runs use explicitly synthetic verification inputs.
- **P1 tetrahedral shear locking:** As quantified in Stage 5.2 (`docs/STAGE5_2_MESH_INTEGRATION.md`), constant-strain P1 tetrahedra under-predict slender bending deflection (`L/W = 5`). Quadratic `TET10` (P2) elements and nonlinear/plasticity/creep models are needed for realistic blade life predictions.

## 4. Technical & Operational Notes

- **Live cloud deployment pending:** Render (`render.yaml`) and Vercel (`frontend/vercel.json`) configs are ready and verified locally, but live public HTTPS deployment verification requires user cloud accounts.
- **Bundle size warning:** Three.js + React Three Fiber produces a `1.14 MB` minified (`320 kB` gzip) Vite bundle; code-splitting is an optional future optimization.
- **In-memory prediction history:** `/api/history` stores up to 100 recent entries in memory and resets on backend restart.
- **Pre-existing dirty notebook:** `notebooks/AeroTwin_Fluid_Thermal_PINN_Training.ipynb` has an unstaged local edit intentionally left untouched.
