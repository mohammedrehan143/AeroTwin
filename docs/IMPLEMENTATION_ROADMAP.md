# AeroTwin — Implementation Roadmap

## Project Vision

AeroTwin aims to develop a physics-informed digital twin for turbine blade thermal analysis and stress prediction.

The system combines computational fluid dynamics (CFD) data, Physics-Informed Neural Networks (PINNs), real sensor observations, thermal modelling, structural analysis, and interactive 3D visualization.

The long-term objective is to predict fluid-flow behaviour, heat distribution, and thermal stress across a turbine blade while reducing dependence on expensive and computationally intensive conventional simulation workflows.

This roadmap describes the existing implementation and the engineering stages required to achieve the complete target use case.

---

## Stage 1 — Existing Foundation

**Status: Implemented**

The current AeroTwin implementation establishes the foundation for turbine surface-temperature prediction and interactive visualization.

### Implemented Components

- NASA EEE-HPT two-stage turbine CFD dataset integration.
- Four turbine blade rows:
  - Stator 1
  - Rotor 1
  - Stator 2
  - Rotor 2
- CFD surface-coordinate and temperature preprocessing.
- Three-dimensional turbine assembly visualization.
- PyTorch-based ThermalPINN v2 architecture.
- Experimental heat-equation physics constraint.
- Phase 9 data-driven prediction models using KNN and MLP.
- Model validation using MAE, RMSE, R², bias, and prediction-error analysis.
- FastAPI backend for model inference.
- React and Three.js frontend.
- Interactive WebGL turbine visualization.
- Temperature prediction and error visualization.
- Thermal analytics, blade inspection, and prediction history.

### Current Scientific Scope

The current implementation predicts steady-state CFD surface static temperature using NASA EEE-HPT simulation data.

ThermalPINN v2 is an experimental physics-informed model. The Phase 9 models currently provide better results on the tested interpolation benchmarks.

The existing system does not yet provide validated volumetric solid-blade temperature or mechanical stress predictions.

---

## Stage 2 — Physics-Informed Fluid and Thermal Modelling

**Status: Partially Complete (3D PIV BR=1/2 Velocity & One-Way Coupled 3D Thermal Advection–Diffusion PASS on Flat-Plate Rig; Rotating EEE-HPT Volumetric Flow & CHT Blocked on Data)**

The next stage will extend the existing PINN architecture to incorporate the governing equations of fluid flow and heat transfer.

### Objectives

- Incorporate the continuity equation.
- Implement Navier–Stokes momentum equations.
- Introduce the fluid energy conservation equation.
- Define appropriate initial and boundary conditions.
- Couple fluid velocity, pressure, and temperature predictions.
- Extend the PyTorch automatic differentiation workflow.
- Develop a multi-component physics-informed loss function.

### Governing Equations

For an incompressible illustrative formulation, the continuity equation is:

\[
\nabla \cdot \mathbf{u}=0
\]

The Navier–Stokes momentum equation is:

\[
\rho\left(
\frac{\partial \mathbf{u}}{\partial t}
+\mathbf{u}\cdot\nabla\mathbf{u}
\right)
=
-\nabla p+\mu\nabla^2\mathbf{u}+\rho\mathbf{g}
\]

A simplified fluid energy equation is:

\[
\rho c_p
\left(
\frac{\partial T}{\partial t}
+\mathbf{u}\cdot\nabla T
\right)
=
k\nabla^2T+Q
\]

For realistic compressible turbine flow, the governing equations must be adapted to compressible-flow conservation laws and appropriate thermodynamic relationships.

### PINN Loss Function

The extended model will use a combined objective:

\[
\mathcal{L}_{total}
=
\lambda_d\mathcal{L}_{data}
+
\lambda_c\mathcal{L}_{continuity}
+
\lambda_m\mathcal{L}_{momentum}
+
\lambda_e\mathcal{L}_{energy}
+
\lambda_b\mathcal{L}_{boundary}
\]

The weighting coefficients will be selected through validation and appropriate physical scaling.

### Expected Outcome

A coupled physics-informed model capable of representing fluid-flow and thermal behaviour, subject to suitable CFD or experimental reference data.

---

## Stage 3 — Real Sensor Data Integration

**Status: Partially Complete (Full Pipeline, NASA Real Sensor Adapter, SI Conversions, Wire Offsets, Scaler, Leakage-Free Splitter & Tests PASS; Hardware Uncertainty/Timestamps & EEE-HPT Blade Sensors Blocked)**

The target use case requires AeroTwin to learn from a limited number of real turbine sensor measurements.

### Objectives

- Develop a sensor-data ingestion pipeline.
- Support temperature and pressure measurements.
- Associate sensor measurements with physical blade coordinates.
- Support timestamps and operating-condition metadata.
- Implement sensor-data cleaning and normalization.
- Handle missing, inconsistent, and noisy measurements.
- Incorporate sensor observations into the PINN data loss.
- Compare predictions against independent sensor measurements.

### Proposed Sensor Data Structure

Each observation should contain:

- Sensor identifier.
- Blade or measurement location.
- X, Y, and Z coordinates.
- Temperature measurement.
- Pressure measurement, when available.
- Timestamp.
- Operating conditions.
- Measurement quality or uncertainty information.

### Expected Outcome

A sensor-informed training and inference pipeline that combines limited real observations with governing physical equations and available simulation data.

**Data requirement:** Actual sensor measurements must be obtained or collected before this stage can be considered experimentally validated. CFD-generated samples must not be labelled as real sensor readings.

---

## Stage 4 — Three-Dimensional Solid Blade Thermal Modelling

**Status: Implementation PASS / Real Turbine CHT BLOCKED — Overall PARTIAL (12/12 Conformal Gmsh Tet Meshes `VALID=True` w/ `0` Pinch Edges, 4-Row 3D P1 FEM Convergence, `Rotor_1` PINN vs FEM `MAE 0.192 K` / `R² 0.999998`, `NASA-CR-167955` Alloys & Separated Scenarios PASS; Cooling CAD, Full Alloy Tables & Real CHT Reference Data Blocked)**

The current AeroTwin model predicts CFD surface temperatures. This stage will extend the thermal analysis into the solid interior of the turbine blade.

### Objectives

- Obtain or generate a volumetric turbine blade mesh.
- Define the fluid and solid computational domains.
- Introduce blade material properties.
- Implement conjugate heat transfer (CHT).
- Model heat conduction within the solid blade.
- Couple fluid-side heat transfer with solid-side conduction.
- Support internal temperature prediction.
- Introduce transient thermal modelling when suitable time-dependent data and boundary conditions are available.

### Required Material Properties

- Thermal conductivity.
- Density.
- Specific heat capacity.
- Temperature-dependent material properties where necessary.

### Thermal Modelling

A simplified transient solid heat-conduction equation is:

\[
\rho_s c_{p,s}
\frac{\partial T_s}{\partial t}
=
\nabla\cdot(k_s\nabla T_s)+Q_s
\]

The fluid-solid interface will require suitable temperature and heat-flux continuity conditions.

### Expected Outcome

A thermal model capable of estimating temperature distribution across both the blade surface and its internal solid domain.

---

## Stage 5 — Thermal Stress Analysis

**Status: Implementation & Analytical Benchmarks PASS (Stages 5.1, 5.2 & 5.3 Complete); Real Rotating-Blade FEA Validation BLOCKED on Alloy Tables, Operating Loads & Reference Data**

- **Implemented & verified:**
  - **Stage 5.1:** Constitutive foundation (`backend/app/physics/structural_mechanics.py`) + PyTorch autodiff residual verification (`src/physics/thermoelasticity.py`).
  - **Stage 5.2:** Strict Gmsh reader/validator (`backend/app/geometry/gmsh_reader.py`), all 4 conformal Stage 4 blade meshes integrated with P1 thermoelastic FEM (`backend/app/physics/structural_fem.py`), independent closed-form analytical benchmarks & coarse/medium/fine refinement (`docs/STAGE5_2_MESH_INTEGRATION.md`).
  - **Stage 5.3:** Centrifugal body-force assembly (`CentrifugalLoadSpec`), exterior-only surface pressure tractions (`PressureLoadSpec`), temperature-dependent isotropic material tables (`TemperatureDependentIsotropicMaterial` with `MA754` orthotropic guard), 4 load cases across all 4 conformal meshes, linear superposition (`~1e-14`), and analytical validation (`docs/STAGE5_3_ADVANCED_THERMOMECHANICAL_LOADING.md`).
  - **Dashboard API & 3D Viewer:** Exposed via `/api/stage5/summary` and `/api/stage5/field/{blade_row}/{load_case}` in the interactive `Physics & Stages` 3D viewer — explicitly watermarked **Synthetic Verification Only — Not NASA Blade Stress**.
- **Externally blocked:** Traceable `MA754` (orthotropic) and `René 150` (T-dependent DS) tables, verified turbine operating RPMs/gas pressures, compliant fir-tree mounts/contact, and independent commercial FEA or experimental strain reference data.

This stage will extend AeroTwin from thermal prediction to mechanical analysis.

Temperature variations cause thermal expansion and can generate mechanical stresses when blade deformation is constrained.

### Objectives

- Define structural material properties.
- Calculate temperature-dependent thermal expansion.
- Implement structural mechanics equations.
- Define mechanical boundary conditions.
- Couple the thermal field with the structural model.
- Calculate displacement and strain.
- Estimate thermal stress distribution.
- Calculate von Mises equivalent stress.
- Identify regions of elevated stress concentration.

### Thermal Strain Relationship

For an isotropic material with a constant coefficient of thermal expansion:

\[
\epsilon_{thermal}=\alpha(T-T_{ref})
\]

Where:

- \(\alpha\) is the coefficient of thermal expansion.
- \(T\) is the predicted temperature.
- \(T_{ref}\) is the reference temperature.

The structural model will use the thermal strain together with mechanical equilibrium and material constitutive relationships to calculate stress.

### Expected Outcome

A coupled thermal-structural analysis workflow that estimates blade displacement and thermal stress under specified operating and mechanical boundary conditions.

---

## Stage 6 — Digital Twin Dashboard Integration

**Status: Local Integration COMPLETE (Turbine Surface CFD/PINN/Error, Flat-Plate Sensor Rig, Thermal Analytics, Predict & Compare, Live Unified Benchmark, 3D Conformal Stage 5.3 Verification, Stage 4 Summary, Stage 7 Live WS Tester & Roadmap Status); Real Volumetric Gas/CHT/Validated Stress Overlays Blocked on External Data**

The current React and Three.js dashboard will be extended to display the outputs of the new physics-informed and thermal-structural models.

The existing interface and turbine assembly visualization will be preserved.

### Existing Dashboard Capabilities

- Interactive two-stage turbine visualization.
- Four blade-row representations.
- Surface temperature visualization.
- Temperature prediction overlays.
- Absolute prediction-error visualization.
- Thermal analytics and hotspot inspection.
- Model performance metrics.
- Prediction history.

### Planned Extensions

- Volumetric internal temperature visualization.
- Fluid velocity and pressure visualization.
- Fluid-solid interface temperature visualization.
- Physics residual visualization.
- Sensor measurement locations.
- Sensor-versus-prediction comparison.
- Thermal expansion and displacement visualization.
- Von Mises stress distribution.
- Stress concentration and critical-region inspection.
- Time-dependent simulation playback.

### Expected Outcome

An integrated engineering dashboard that allows users to explore turbine geometry, thermal behaviour, model predictions, and structural analysis results in three dimensions.

---

## Stage 7 — Real-Time Inference and Computational Performance Validation

**Status: Local Streaming & Latency Validation COMPLETE (`WS /ws/predict`, Live Dashboard WS Tester, `results/validation/stage7_streaming_and_latency.json`: `mean 8.40 ms` / `p95 16.44 ms` / `119.1 req/s`, `peak 19.27 MB`); Conventional CFD Solver Runtime Comparison Blocked (No CFD Solver Run in Environment)**

This stage will connect the modelling pipeline to the dashboard and evaluate the practical computational benefits of AeroTwin.

### Objectives

- Implement live sensor-data ingestion.
- Add WebSocket or another suitable streaming mechanism.
- Support inference under updated operating conditions.
- Stream prediction results to the dashboard.
- Update thermal and structural visualizations without full-page reloads.
- Measure backend inference latency.
- Evaluate model performance under different operating conditions.
- Compare surrogate inference time against a comparable conventional CFD workflow.
- Measure computational resource consumption.
- Document accuracy and computational trade-offs.

### Performance Metrics

- Single-point inference latency.
- Batch inference latency.
- End-to-end dashboard update latency.
- CPU and GPU utilization.
- Memory consumption.
- Temperature prediction MAE and RMSE.
- Physics residual magnitude.
- CFD reference simulation runtime.
- Surrogate prediction runtime.

### Expected Outcome

A tested prediction and visualization pipeline with measured latency and computational performance.

Claims about reduced CFD computation time will be made only after comparison against a defined reference workflow.

---

## Stage 8 — Final Deployment and Release

**Status: Release Prep & Local Verification COMPLETE (`108/108` Automated Tests, `npm run lint/build` Exit `0`, Local E2E Smoke, Final Delivery Docs); Live Cloud Deployment Verification Pending External Render/Vercel Accounts**

The final stage will prepare AeroTwin for public access and demonstration.

### Backend Deployment

- Deploy the FastAPI application.
- Configure production environment variables.
- Configure allowed frontend origins.
- Verify dataset and checkpoint availability.
- Configure model-loading and startup behaviour.
- Add health-check monitoring.
- Verify API reliability.

### Frontend Deployment

- Build and deploy the React application.
- Configure the production backend API URL.
- Verify Three.js rendering.
- Test all dashboard navigation and visualization features.
- Verify prediction requests and responses.

### Scientific Verification

- Verify model checkpoint integrity.
- Confirm reproducibility of selected benchmark results.
- Validate API predictions against reference results.
- Verify OOD warnings.
- Test all available blade rows.
- Document model limitations and supported prediction domains.

### Documentation

- Update the project README.
- Document the system architecture.
- Document dataset sources and preprocessing.
- Document model training and inference.
- Include scientific validation results.
- Document API endpoints.
- Provide deployment instructions.
- Clearly distinguish implemented capabilities from planned capabilities.

### Expected Outcome

A publicly accessible AeroTwin application with a reproducible backend, interactive frontend, scientific documentation, and clearly defined model limitations.

---

## Final Target Architecture

The intended complete AeroTwin workflow is:

```text
Turbine Geometry + CFD Data + Real Sensor Measurements
                         |
                         v
                 Data Preprocessing
                         |
                         v
          Physics-Informed Fluid-Flow Model
             (Continuity + Momentum)
                         |
                         v
              Fluid Energy Modelling
                         |
                         v
             Conjugate Heat Transfer
                         |
                         v
             Solid Blade Temperature
                         |
                         v
             Structural Mechanics Model
                         |
                         v
              Thermal Stress Analysis
                         |
                         v
                  FastAPI Backend
                         |
                         v
             React + Three.js Dashboard
                         |
                         v
          Interactive Turbine Digital Twin
```

---

## Project Completion Criteria

AeroTwin will be considered to have achieved its complete target use case when:

1. The fluid-flow and energy governing equations are incorporated and verified in the PINN.
2. The model is trained and evaluated using both simulation data and real sensor measurements.
3. Temperature predictions are available throughout the solid blade domain.
4. Thermal stress is calculated using a validated structural mechanics workflow.
5. The dashboard visualizes fluid, thermal, and structural predictions.
6. Updated predictions can be delivered through a tested streaming pipeline.
7. Prediction accuracy and computational savings are demonstrated against suitable reference workflows.
8. The complete application is deployed with reproducible documentation.

**Scientific integrity statement:** AeroTwin's existing implementation is a steady-state CFD surface-temperature prediction system with an experimental PINN and data-driven surrogate models. The remaining stages describe the planned development required to achieve the complete fluid-thermal-structural digital twin. Planned capabilities must not be presented as implemented or validated until the corresponding engineering work and verification are complete.