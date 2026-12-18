# AeroTwin

## Project Overview

AeroTwin is a physics-informed digital twin project for turbine-blade thermal prediction and mechanical stress analysis. It aims to create a virtual representation of a turbine blade that can estimate its thermal and mechanical behaviour using simulation data and limited sensor observations.

The project combines scientific computing, physics-informed machine learning, a backend API, and interactive 3D visualization. By incorporating physical equations into the learning process, the model is intended to produce predictions that are informed by both available data and the underlying physics.

## System Architecture

The proposed workflow is:

1. **Geometry and simulation data** — Use turbine geometry and relevant CFD/simulation data as the starting point.
2. **Data preprocessing** — Prepare the geometry, simulation outputs, and available observations for model training and inference.
3. **Physics-informed model** — Build a Physics-Informed Neural Network (PINN) in PyTorch. Automatic differentiation can be used to calculate derivatives needed for physics-based loss terms.
4. **Prediction** — Estimate thermal behaviour and use the resulting thermal information in mechanical stress analysis.
5. **Backend API** — Expose model inference and related operations through a FastAPI service.
6. **3D dashboard** — Present the turbine-blade model and prediction results through a React and Three.js interface.

### Architecture at a glance

```text
Turbine Geometry + CFD / Simulation Data + Sparse Observations
                              |
                              v
                     Data Preprocessing
                              |
                              v
                  PyTorch PINN Model
             (data loss + physics-based loss)
                              |
                              v
              Thermal and Stress Prediction
                              |
                              v
                       FastAPI Backend
                              |
                              v
                React + Three.js Dashboard
                              |
                              v
             Interactive 3D Digital Twin View
```

## Core Technologies

| Area | Technologies |
|---|---|
| Machine learning | PyTorch, Physics-Informed Neural Networks (PINNs), automatic differentiation |
| Scientific computing | NumPy, SciPy, Pandas |
| Geometry and simulation workflow | NASA turbine data, Gmsh, meshio, FEniCSx |
| Backend | Python, FastAPI |
| Frontend and visualization | React, TypeScript, Three.js |
| Compute | NVIDIA GPU (RTX 5060 Ti target hardware) |

These are the technologies identified for the project architecture; individual tools may be introduced as the implementation progresses.

## Key Project Components

- **Turbine representation:** Work with turbine-blade geometry and simulation inputs.
- **Physics-informed learning:** Incorporate relevant governing physics, including fluid-flow and heat-transfer relationships, into the model's training objective.
- **Sparse-data learning:** Explore prediction when only limited observation data is available.
- **Thermal analysis:** Predict temperature behaviour across the turbine blade.
- **Mechanical analysis:** Use thermal results and relevant material/mechanical relationships to estimate stress.
- **Digital twin visualization:** Display the blade and its predicted fields in an interactive 3D dashboard.

## Intended Workflow

1. Prepare turbine geometry and simulation/observation data.
2. Preprocess the inputs and define the required physical quantities and boundary conditions.
3. Develop and train the PINN using data-driven and physics-based loss terms.
4. Evaluate thermal predictions and the related stress-analysis workflow.
5. Serve predictions through FastAPI.
6. Visualize the turbine geometry and model outputs in the React/Three.js dashboard.

## Project Goal

The goal of AeroTwin is to bring physics-informed machine learning and interactive 3D visualization together in a turbine-blade digital twin. The project focuses on making thermal and stress predictions more useful and interpretable by connecting model outputs to the turbine's geometry and physical behaviour.
