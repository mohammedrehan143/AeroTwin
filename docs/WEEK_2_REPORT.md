# AeroTwin — Week 2 Progress Report

## Overview

During Week 2, the AeroTwin work moved from dataset exploration into an experimental physics-informed temperature-prediction pipeline. The main deliverable was a consolidated PyTorch/Jupyter Notebook workflow for inspecting the NASA EEE two-stage high-pressure-turbine CFD data, preparing the surface samples, defining the candidate heat-conduction physics, training and evaluating a PINN, and exporting a versioned model checkpoint. The work also established the limitations of the available data so that the model's outputs would not be misrepresented as validated internal blade temperatures or thermal-stress predictions.

## Work completed

### 1. Dataset inspection and preprocessing

- Inspected the NASA EEE two-stage HPT surface CFD files for the four blade rows: Stator 1, Rotor 1, Stator 2 and Rotor 2.
- Identified the available spatial coordinates and CFD fields, including `StaticTemperature[K]`, pressure, heat flux and wall-related variables.
- Confirmed that the inspected data are steady-state (`sol_time = 0.0`) and that `WallTemperature[K]` is zero for the adiabatic-wall setup.
- Confirmed that these files provide surface CFD values, not verified transient temperature labels throughout the solid blade volume.
- Organized the development workflow around reproducible preprocessing and preservation of the original source data.

### 2. PINN development and mathematical formulation

- Consolidated the model development into `notebooks/AeroTwin_PINN_Development.ipynb`, covering data inspection, preprocessing, scaling, model definition, automatic differentiation, collocation sampling, training, evaluation, visualization and checkpoint export.
- Implemented a PyTorch multilayer perceptron with four inputs `(x, y, z, t)`, five 128-unit hidden layers with Tanh activations, and one temperature output.
- Implemented a heat-conduction operator with a steady/transient regime switch. For the current steady-state dataset, the notebook uses a dimensionless normalized Laplacian residual as a physics-based smoothness regularizer.
- Used PyTorch automatic differentiation to obtain the required spatial and temporal derivatives.
- Improved collocation sampling so points are drawn within the four blade-row domains rather than empty regions between blade rows.
- Reworked the spatial evaluation split to hold out a spanwise region, reducing the risk of overly optimistic results from randomly splitting neighboring surface points.
- Exported the experimental v2 checkpoint separately, preserving the earlier checkpoint.

### 3. Training evaluation and limitations

The experimental ThermalPINN v2 checkpoint was evaluated against held-out surface CFD samples. The recorded overall test metrics are:

| Metric | Result |
|---|---:|
| Test MAE | 14.576 K |
| Test RMSE | 20.049 K |
| Global test R² | 0.9808 |
| Constant blade-row-mean baseline MAE | 4.3048 K |

The global R² is dominated by the large temperature differences between blade rows. All per-row R² values are negative, and the simple row-mean baseline has lower MAE than the PINN. Therefore, the global R² must not be presented on its own as evidence of strong local prediction accuracy. The model remains experimental and requires further validation and improvement.

### 4. Backend and digital-twin integration

The experimental ThermalPINN v2 checkpoint was subsequently connected to a dedicated CPU-compatible FastAPI inference service. The integration includes strict checkpoint loading, input validation, normalization, spatial/time out-of-domain warnings, and prediction-versus-CFD error information. The dashboard work added views for actual CFD temperature, PINN v2 prediction and absolute prediction error, together with status and validation limitations.

The integration is an experimental surface-CFD surrogate workflow. It does not turn the current model into a validated solid-blade thermal solver.

## Mathematical foundation

The candidate transient solid heat-conduction equation documented for a future physically validated solid-domain model is:

\[
\rho_s c_{p,s}\frac{\partial T_s}{\partial t}
=\nabla\cdot(k_s\nabla T_s)
\]

For constant, isotropic conductivity:

\[
\frac{\partial T_s}{\partial t}
=\alpha\nabla^2T_s,
\qquad
\alpha=\frac{k_s}{\rho_s c_{p,s}}
\]

For the current steady-state notebook regime, the time derivative is set to zero and the implemented normalized residual is based on:

\[
\hat R_{steady}
=-\nabla_{\hat{x}}^2\hat T_\theta
\]

where \(\hat{x}\) and \(\hat T\) denote normalized coordinates and temperature. This is used as a dimensionless Laplacian smoothness regularizer on the available steady-state surface data; it should not be confused with a validated transient solid heat-conduction solution.

The planned combined training objective is documented as a weighted combination of data, physics, initial-condition and boundary-condition terms. The exact terms and weights must match the implemented experiment and verified physical boundary conditions.

## Week 2 outcome

By the end of Week 2, AeroTwin had an end-to-end experimental PINN development workflow, a versioned ThermalPINN v2 checkpoint, documented evaluation results and an initial FastAPI/3D-dashboard integration. The most important outcome was not only the model pipeline, but also a clearer understanding of what the current NASA dataset can and cannot validate. The next stage is to improve local predictive performance and obtain suitable volumetric solid-temperature data, material properties and physically justified boundary conditions before claiming internal blade-temperature or thermal-stress prediction capability.
