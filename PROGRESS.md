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
