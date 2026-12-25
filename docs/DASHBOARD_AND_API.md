# AeroTwin Phase 10 — Interactive 3D Dashboard & FastAPI Inference Guide

> **Scientific Scope:** AeroTwin currently predicts **steady-state CFD surface `StaticTemperature[K]`** using the NASA EEE 2-Stage HPT dataset (`EEE-HPT-2_Stage.zip`). It is an **experimental CFD surface-temperature surrogate**, **not** a validated solid-blade thermal or thermoelastic stress digital twin.

---

## 1. Architecture Overview

- **Backend (`backend/app/main.py`):** FastAPI service loading the Phase 9 model registry (`checkpoints/phase9/aerotwin_model_registry_phase9.json`), checkpoints (`checkpoints/phase5_per_row/`), and CFD surface geometry (`EEE-HPT-2_Stage.zip`).
- **Frontend (`frontend/`):** React + TypeScript + Vite + Three.js / React Three Fiber dark technical dashboard with 5 pages: Overview, 3D Blade Visualization, Temperature Prediction, Model Performance, and Prediction History.

---

## 2. Installation Instructions

### Backend
```bash
cd backend
pip install -r requirements.txt
```

### Frontend
```bash
cd frontend
npm install
```

---

## 3. Local Startup Instructions

1. **Start FastAPI Backend** (from `AeroTwin/backend`):
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
2. **Start React Dashboard** (from `AeroTwin/frontend`):
   ```bash
   npm run dev
   ```
   Open `http://localhost:5173` in your browser (Vite proxies `/api/*` to `http://127.0.0.1:8000`).

---

## 4. API Documentation

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | `GET` | Returns backend status, registry load state, and per-row/task model availability. |
| `/api/registry` | `GET` | Returns the Phase 9 model registry entries and validation metrics. |
| `/api/geometry?stride=2` | `GET` | Returns actual `(x_m, y_m, z_m)` airfoil surface coordinates and `StaticTemperature[K]` from `EEE-HPT-2_Stage.zip`. |
| `/api/predict` | `POST` | Single-point prediction (`blade_row`, `task`, `x_m`, `y_m`, `z_m`) returning `temperature_K`, `selected_model`, `nn_dist_mm`, and `ood_warning`. |
| `/api/predict/batch` | `POST` | Batch prediction (`blade_row`, `task`, `coordinates_m: [[x, y, z], ...]`). |
| `/api/history` | `GET` | Returns session prediction history. |

### Example Request (`POST /api/predict`)
```json
{
  "blade_row": "Stator_1",
  "task": "interpolation",
  "x_m": 6.325,
  "y_m": -0.025,
  "z_m": 0.345
}
```

---

## 5. Model Registry Explanation

The Phase 9 registry (`checkpoints/phase9/aerotwin_model_registry_phase9.json`) freezes the task-aware selection:
- **Spatial Interpolation (`interpolation`):** `Stator_1` (`5-NN`), `Rotor_1` (`10-NN`), `Stator_2` (`10-NN`), `Rotor_2` (`5-NN`).
- **Axial Extrapolation (`extrapolation`):** `Stator_1` (`10-NN`), `Rotor_1` (`Independent_MLP` loaded from `phase5_per_row/p7_bmB_extrap_Rotor_1_mlp.pt`), `Stator_2` (`5-NN`), `Rotor_2` (`10-NN`).

Models are **never retrained** at request time. Nearest-neighbor distance (`nn_dist_mm`) is a geometric coverage check for OOD warnings, **not** a calibrated uncertainty interval.

---

## 6. Dataset & Geometry Limitations

1. `EEE-HPT-2_Stage.zip` contains steady-state adiabatic-wall gas-phase CFD surface solutions (`sol_time = 0.0`, `WallTemperature[K] = 0.0`), not solid-blade interior temperatures.
2. No solid volume mesh, solid alloy thermal properties, or cooling-hole thermal BCs are available.
3. The 3D viewer renders the actual `Airfoil SurfData` surface point clouds from `EEE-HPT-2_Stage.zip` directly in engine coordinates (`m` / `mm`).

---

## 7. Deployment Configuration (Environment Variables)

All paths are configurable via environment variables (no hardcoded Colab paths):
- `AEROTWIN_ROOT`: Repository root path.
- `AEROTWIN_REGISTRY_PATH`: Path to `aerotwin_model_registry_phase9.json`.
- `AEROTWIN_CHECKPOINT_DIR`: Directory containing `phase5_per_row/` checkpoints.
- `AEROTWIN_DATA_PATH`: Path to `EEE-HPT-2_Stage.zip`.
- `AEROTWIN_PROCESSED_CSV`: Optional path to `eee_hpt_airfoil_surface_clean.csv`.
- `AEROTWIN_CORS_ORIGINS`: Comma-separated allowed frontend origins.
- `VITE_API_URL`: Frontend API base URL for production builds.
