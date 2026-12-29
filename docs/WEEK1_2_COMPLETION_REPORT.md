# AeroTwin — Week 1 & Week 2 Completion Report

**Status:** Week 1 and Week 2 completed  
**Project:** AeroTwin — Physics-Informed Thermal Prediction for the NASA EEE 2-Stage High-Pressure Turbine

## Summary

The first two weeks established the data and modelling foundation for AeroTwin and produced an experimental Physics-Informed Neural Network (PINN) workflow for turbine-blade surface-temperature prediction. Week 1 focused on understanding the project, inspecting the available NASA EEE turbine data, and preparing the initial modelling foundation. Week 2 moved into PINN implementation, training, evaluation, and documentation.

## Week 1 — Foundation and Dataset Understanding

**Status: Completed**

Work completed:
- Established the AeroTwin problem scope and the initial thermal-prediction objective.
- Inspected the NASA EEE 2-stage high-pressure-turbine dataset and its available CFD surface variables.
- Identified the four blade rows: Stator 1, Rotor 1, Stator 2, and Rotor 2.
- Reviewed the available spatial coordinates and thermal/flow-related fields, including static temperature.
- Began organizing the data and modelling workflow for reproducible experimentation.
- Reviewed the heat-conduction equation as the physical foundation for the planned PINN approach.

**Week 1 outcome:** The dataset, project scope, and initial physics-based modelling direction were understood and established. The available data's limitations were also identified: the inspected NASA data are steady-state gas-phase surface CFD data, not verified transient temperature measurements throughout the solid blade.

## Week 2 — PINN Development, Training and Evaluation

**Status: Completed**

Work completed:
- Developed the experimental ThermalPINN workflow in PyTorch.
- Implemented a neural network taking spatial coordinates and time `(x, y, z, t)` as inputs and predicting temperature.
- Used automatic differentiation to calculate the derivatives required by the physics-based residual.
- Implemented data and physics-based loss components for the current steady-state experiment.
- Added collocation-point sampling within the blade-row domains.
- Trained and evaluated the experimental ThermalPINN v2 model.
- Saved a versioned model checkpoint and documented the experiment, evaluation results, and limitations.
- Established an initial inference/dashboard integration for comparing CFD surface temperature, PINN prediction, and prediction error.

The current experiment uses a normalized steady-state Laplacian residual as a physics-based smoothness regularizer. It must not be described as a validated transient solid-blade heat-conduction solver.

**Week 2 outcome:** An end-to-end experimental PINN development and evaluation workflow was completed, with a saved checkpoint and documented results. The evaluation also showed that global metrics alone can be misleading; per-blade-row results and baseline comparisons are important.

## Question Asked: What Is Data Loss?

**Simple explanation:** Data loss measures how far the model's predicted values are from the actual reference values in the dataset.

In AeroTwin, the model predicts a temperature and compares it with the corresponding reference CFD surface temperature. The difference contributes to the data loss. A smaller data loss generally means the predictions are closer to the reference data.

A common choice is Mean Squared Error (MSE):

\[
L_{data} = \frac{1}{N}\sum_{i=1}^{N}(T_{pred,i}-T_{ref,i})^2
\]

Where:
- `T_pred` is the temperature predicted by the PINN.
- `T_ref` is the reference temperature from the CFD dataset.
- `N` is the number of compared samples.

**How to explain it during a presentation:** “Data loss tells us how far our model's predicted temperature is from the reference CFD temperature. During training, the model adjusts its parameters to reduce this difference. Since AeroTwin is physics-informed, it also uses a physics-based loss to encourage predictions to follow the selected heat-equation constraint.”

## Overall Status After Week 2

| Area | Status |
|---|---|
| Project and dataset foundation | Completed |
| Initial thermal-physics formulation | Completed |
| Experimental PINN implementation | Completed |
| Training and evaluation workflow | Completed |
| Checkpoint and experiment documentation | Completed |
| Initial inference/dashboard integration | Established |

## Scientific Scope and Limitations

The current NASA EEE dataset inspected by AeroTwin contains steady-state gas-phase CFD surface static-temperature values. It does not, by itself, provide validated transient solid-blade internal temperatures, a complete solid-domain thermal dataset, or all material and boundary-condition information needed to validate a full solid heat-transfer model.

Therefore, the current PINN should be presented as an experimental surface-CFD temperature surrogate with a physics-based regularization term. Claims about validated internal blade temperature, coupled conjugate heat transfer, or thermoelastic stress require additional physical data and validation.

---

**Conclusion:** Week 1 and Week 2 are completed. Week 1 established the project and dataset foundation; Week 2 delivered the experimental PINN development, training, evaluation, and initial integration workflow.
