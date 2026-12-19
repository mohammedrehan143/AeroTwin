# AeroTwin — Project File Structure

This document describes the proposed repository layout for AeroTwin. It is a starting structure for development, so some folders and files may be added as the implementation grows.

```text
AeroTwin/
├── backend/
│   ├── app/
│   │   ├── api/                  # FastAPI routes and request handling
│   │   ├── core/                 # Configuration and shared application settings
│   │   ├── services/             # Prediction and simulation service logic
│   │   └── main.py               # FastAPI application entry point
│   ├── tests/                    # Backend tests
│   └── requirements.txt          # Python dependencies
│
├── data/
│   ├── raw/                      # Original turbine and sensor datasets
│   ├── processed/                # Cleaned and transformed datasets
│   └── README.md                 # Dataset notes and source information
│
├── models/
│   ├── pinn/                     # Physics-Informed Neural Network code
│   ├── checkpoints/              # Saved model weights and checkpoints
│   └── README.md                 # Model notes and training details
│
├── simulation/
│   ├── geometry/                 # Turbine-blade geometry files
│   ├── meshes/                   # Generated computational meshes
│   ├── cfd/                      # CFD inputs, outputs, and related scripts
│   └── preprocessing/            # Data preparation for simulation and training
│
├── frontend/
│   ├── public/                   # Static assets
│   └── src/
│       ├── components/           # Reusable UI components
│       ├── pages/                # Dashboard pages and views
│       ├── visualizations/       # Three.js 3D turbine visualizations
│       ├── services/             # API communication
│       └── types/                # TypeScript types and interfaces
│
├── notebooks/                    # Experiments, exploration, and analysis
├── docs/                         # Architecture, workflow, and project documentation
├── scripts/                      # Utility scripts for data and model workflows
├── .gitignore
├── README.md
└── requirements.txt              # Optional root-level development dependencies
```

## Folder responsibilities

- **backend/** — Exposes the model and simulation functionality through a FastAPI service.
- **data/** — Keeps raw and processed datasets separate so original data remains unchanged.
- **models/** — Contains PINN implementation, training code, and saved checkpoints.
- **simulation/** — Organizes turbine geometry, mesh generation, CFD resources, and preprocessing.
- **frontend/** — Hosts the dashboard and 3D visualization interface.
- **notebooks/** — Supports experimentation and exploratory data analysis.
- **docs/** — Stores technical documentation and project decisions.
- **scripts/** — Holds repeatable helper scripts used across the project.

## Development note

This is the planned structure, not a claim that every directory or module has already been implemented. Add files as each component is developed, and keep large datasets, generated meshes, and model checkpoints out of Git when they are not suitable for version control.
