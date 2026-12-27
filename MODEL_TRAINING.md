# AeroTwin — Model Training Steps

## 1. Training objective

AeroTwin's first learning milestone is a Physics-Informed Neural Network (PINN) for transient temperature prediction inside a turbine-blade solid. The initial model is based on transient heat conduction:

\[
\rho_s c_{p,s}\frac{\partial T}{\partial t}
=\nabla\cdot(k_s\nabla T)
\]

where T is solid temperature, rho_s is density, cp_s is specific heat capacity and k_s is thermal conductivity.

For constant, isotropic conductivity, this reduces to:

\[
\frac{\partial T}{\partial t}
=\alpha\nabla^2 T,
\qquad
\alpha=\frac{k_s}{\rho_s c_{p,s}}
\]

This is the proposed starting model. Confirm the dataset's variables, units, material properties and boundary conditions before treating the equation as the final physical model. A coupled fluid-solid conjugate heat-transfer (CHT) PINN is a later extension, not part of the first training milestone.

## 2. End-to-end training workflow

### Step 1 — Inspect and verify source data

- Inventory the NASA EEE 2-Stage HPT CFD and EEE Geometry/Grid/Boundary Conditions resources.
- Record file names, formats, units, coordinate conventions, mesh details and variable definitions.
- Identify which fields are actually available: geometry, mesh coordinates, temperature, pressure, velocity, heat flux and boundary-condition values.
- Check for missing values, invalid coordinates, inconsistent units and duplicate records.
- Keep original source files unchanged under data/raw/; write transformed files to data/processed/.
- Do not assume the CFD resources contain transient solid-temperature labels. If they do not, identify a suitable thermal reference simulation or measurement source before supervised temperature training.

### Step 2 — Define the physical domain and material parameters

- Establish the blade's coordinate system and identify the solid domain.
- Define the time range and operating conditions represented by each simulation.
- Collect or verify material properties: density rho_s, specific heat capacity cp_s, and thermal conductivity k_s. If conductivity varies with temperature, represent it as k_s(T).
- Specify initial temperature and each boundary condition: prescribed temperature, prescribed heat flux, or convection with an ambient/fluid temperature and heat-transfer coefficient.
- Document assumptions and units alongside the configuration.

### Step 3 — Prepare training data

- Convert source data into consistent tabular or tensor form containing spatial coordinates, time and available temperature observations.
- Remove invalid samples and resolve unit inconsistencies.
- Normalize coordinates, time and temperature for stable optimization; retain the scaling parameters for inference and checkpoint metadata.
- Separate complete simulation cases, operating conditions or geometries into training, validation and test groups. Do not randomly split neighboring points from the same simulation across these groups, because this can leak highly correlated information.
- Sample three point sets: observed data points, interior collocation points, and boundary/initial-condition points.

### Step 4 — Build the PINN

Use PyTorch to define a fully connected neural network:

- Inputs: normalized (x, y, z, t) coordinates.
- Output: normalized solid temperature T_theta(x, y, z, t).
- Start with a modest multilayer perceptron (for example, 4 input features, several hidden layers with tanh activation, and 1 output). Treat layer width and depth as tunable hyperparameters, not fixed physical facts.
- Use torch.autograd.grad to calculate the time derivative and spatial derivatives required by the heat equation.

### Step 5 — Implement the physics residual

For constant isotropic conductivity, calculate:

\[
R_T =
\rho_s c_{p,s}\frac{\partial T_\theta}{\partial t}
- k_s\left(
\frac{\partial^2 T_\theta}{\partial x^2}
+\frac{\partial^2 T_\theta}{\partial y^2}
+\frac{\partial^2 T_\theta}{\partial z^2}
\right)
\]

The interior physics loss is the mean squared residual:

\[
L_{PDE}=\frac{1}{N_f}\sum_{i=1}^{N_f}(R_T^{(i)})^2
\]

If the verified model is two-dimensional, use only the corresponding two spatial derivatives. If material conductivity is spatially or temperature dependent, implement the full divergence term nabla dot (k_s nabla T_theta), rather than assuming it equals k_s times the Laplacian.

### Step 6 — Implement data, initial and boundary losses

- Data loss: mean squared error between predicted and observed/reference temperatures.
- Initial-condition loss: enforces the specified temperature field at the initial time.
- Boundary-condition loss: enforces the correct condition on each boundary. For example, a prescribed-temperature boundary penalizes temperature mismatch; a prescribed-flux boundary penalizes normal heat-flux mismatch; a convection boundary penalizes the convective heat-flux balance.

A practical combined objective is:

\[
L_{total}
=\lambda_d L_{data}
+\lambda_p L_{PDE}
+\lambda_i L_{initial}
+\lambda_b L_{boundary}
\]

Choose and tune the lambda weights using validation behaviour and the relative scales of the losses. Log each component separately; a decreasing total loss alone does not prove that the physics constraints are satisfied.

### Step 7 — Train the network

1. Set random seeds and select CPU or CUDA device.
2. Initialize the network and optimizer.
3. Sample or load data, interior, boundary and initial-condition points.
4. Run the forward pass to predict temperature.
5. Use automatic differentiation to calculate derivatives and the PDE residual.
6. Calculate all loss components and their weighted sum.
7. Clear gradients, backpropagate and update network parameters.
8. Evaluate validation losses at regular intervals.
9. Use a learning-rate scheduler and early stopping if validation performance stops improving.
10. Save the best checkpoint and training configuration.

Start with Adam for stable initial optimization. L-BFGS can optionally be used for a final refinement stage after the Adam solution is stable. Epoch count, learning rate, collocation-point counts and loss weights must be selected experimentally; do not report them as established until an actual training run has been completed.

### Step 8 — Validate and evaluate

Evaluate on held-out simulation cases or operating conditions that were not used for optimization. Report:

- Temperature MAE and RMSE in physical units.
- Relative error where the reference scale makes it meaningful.
- PDE residual statistics at unseen interior points.
- Initial- and boundary-condition errors.
- Predicted-versus-reference temperature plots and spatial/temporal error maps.
- Performance across the different operating conditions represented in the data.

Compare the PINN against an appropriate CFD or numerical reference. Record the split strategy, data version, configuration, random seed and software environment with every result.

### Step 9 — Save model artifacts

Save a reproducible checkpoint containing at least:

- Model state dictionary.
- Model architecture and hyperparameters.
- Coordinate/time/temperature normalization parameters.
- Material properties and governing-equation configuration.
- Training data version or manifest.
- Optimizer/scheduler state when resuming training.
- Epoch, validation metrics and random seed.

Keep large checkpoints out of Git when appropriate; store them in the project's designated artifact storage and document their version and location.

### Step 10 — Extend to thermal stress

Temperature prediction is the first milestone. Thermal stress is a downstream mechanics problem and cannot be inferred from the heat equation alone. The extension requires verified Young's modulus, Poisson's ratio, coefficient of thermal expansion, mechanical constraints and relevant loads. Use the predicted temperature field in a thermoelastic model, then validate stress and displacement against a suitable structural reference simulation.

## 3. Planned implementation modules

The following are suggested responsibilities; create the modules as the implementation is built.

| Module | Responsibility |
|---|---|
| data/README.md | Dataset inventory, provenance, units and variable definitions |
| simulation/preprocessing/ | Geometry/mesh/CFD parsing and preprocessing |
| models/pinn/ | Network definition, PDE residuals and loss functions |
| scripts/ | Repeatable training and evaluation entry points |
| models/checkpoints/ | Local checkpoint output (normally excluded from Git) |
| docs/ | Experiment records, assumptions and validation reports |

## 4. Current status and scope

This document describes the planned training procedure, not completed model training. The repository's current modelling decision is to begin with transient solid heat conduction and verify the available NASA data before finalizing the PDE, boundary conditions and training configuration. Coupled CHT and thermoelastic stress analysis remain later extensions. Do not claim trained weights, accuracy metrics or convergence until the corresponding experiments have actually been run and recorded.


## 11. Current notebook equation and implementation scope

The general candidate equation for transient heat conduction inside a solid blade is:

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

This is the proposed solid-domain physical model. It must not be described as the equation currently validated by the available dataset: the inspected NASA EEE data are steady-state surface CFD data, with \(t_s=0\) and adiabatic-wall values, rather than transient internal solid-blade temperature measurements.

### Current steady-state notebook residual

In `notebooks/AeroTwin_PINN_Development.ipynb`, the `HeatConductionEquation` implementation has a steady/transient switch. For the current `regime_mode="steady"`, it computes the dimensionless normalized Laplacian residual:

\[
\hat R_{steady}
=-\left(
\frac{\partial^2\hat T_\theta}{\partial\hat x^2}
+
\frac{\partial^2\hat T_\theta}{\partial\hat y^2}
+
\frac{\partial^2\hat T_\theta}{\partial\hat z^2}
\right)
=-\nabla_{\hat x}^{2}\hat T_\theta
\]

Here, \(\hat x,\hat y,\hat z\) and \(\hat T\) are normalized coordinates and temperature. The notebook uses this dimensionless residual as a steady-state Laplacian smoothness regularizer. In transient mode, the operator returns the normalized time derivative minus the normalized spatial Laplacian:

\[
\hat R_{transient}
=\frac{\partial\hat T_\theta}{\partial\hat t}
-\nabla_{\hat x}^{2}\hat T_\theta
\]

The PINN prediction is \(T_\theta(x,y,z,t)\), with four input features \((x,y,z,t)\) and one temperature output. The current v2 network is a Tanh multilayer perceptron with architecture `4 -> 128 x 5 -> 1` (66,817 trainable parameters). PyTorch automatic differentiation is used to calculate derivatives.

### Interpretation and scientific scope

- The normalized steady Laplacian is the physics-based regularization actually implemented for the current steady-state surface-CFD experiment.
- It is not evidence that the current model solves transient heat conduction inside the blade solid.
- The CFD target is gas-phase surface `StaticTemperature[K]`; it is not verified solid-metal temperature.
- The current dataset does not provide transient observations, a solid interior mesh, verified solid material properties or the complete thermal boundary conditions needed for a validated solid heat-transfer solution.
- Coupled fluid-solid conjugate heat transfer (CHT) and thermoelastic stress analysis remain future extensions requiring additional data and validation.

Report experimental metrics alongside per-blade-row metrics and a baseline. Do not use global R² alone as evidence of local predictive accuracy.
