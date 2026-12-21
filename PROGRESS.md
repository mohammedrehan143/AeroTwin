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
