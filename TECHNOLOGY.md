# AeroTwin — Technology Stack

This document summarizes the technologies selected for AeroTwin, a physics-informed digital twin for turbine-blade thermal prediction and mechanical stress analysis.

## 1. Machine Learning and Physics-Informed Modelling

- **Python** — Main programming language for model development and scientific workflows.
- **PyTorch** — Neural-network development and model training.
- **Physics-Informed Neural Networks (PINNs)** — Combine available data with governing physical equations through a physics-based training loss.
- **Automatic differentiation** — Calculate derivatives required by the physics-informed loss terms.

## 2. Scientific Computing and Data Processing

- **NumPy** — Numerical arrays and mathematical operations.
- **SciPy** — Scientific and numerical computing utilities.
- **Pandas** — Dataset loading, cleaning, preprocessing, and analysis.

## 3. Geometry, Mesh and Simulation

- **Gmsh** — Turbine geometry and mesh generation.
- **meshio** — Reading and converting mesh formats.
- **FEniCSx** — Finite-element and numerical simulation workflows.
- **CFD / simulation data** — Physical and flow-related inputs for model development and validation.
- **NASA turbine-related datasets** — Reference data sources for turbine modelling, where applicable.

## 4. Backend

- **FastAPI** — Python API layer for serving model predictions and connecting the model to the dashboard.

## 5. Frontend and 3D Visualization

- **React** — Dashboard user interface.
- **TypeScript** — Typed frontend development.
- **Three.js** — Interactive 3D rendering of turbine geometry and prediction results.

## 6. Compute

- **NVIDIA GPU** — GPU acceleration for model training and numerical workloads. The RTX 5060 Ti is the current target hardware.

## Technology Workflow

```text
Datasets + Turbine Geometry + Simulation Inputs
                    |
                    v
       Python Data Preprocessing
          (NumPy / Pandas)
                    |
                    v
       PyTorch Physics-Informed Model
        (PINN + Automatic Differentiation)
                    |
                    v
       Thermal and Stress Predictions
                    |
                    v
             FastAPI Backend
                    |
                    v
       React + TypeScript Dashboard
                    |
                    v
          Three.js 3D Visualization
```

## Notes

The technologies above describe the project's selected architecture and planned implementation stack. Not every listed tool should be interpreted as already integrated or production-ready. Components will be marked as implemented as development progresses.
