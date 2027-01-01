# AeroTwin — FastAPI API Documentation

Base URL (local dev): `http://127.0.0.1:8000` | Interactive OpenAPI UI: `/docs` | ReDoc: `/redoc`.

All coordinates use **SI metres (`m`)**, times use **seconds (`s`)**, and temperatures use **kelvin (`K`)**.

## Endpoint Summary

| Method | Path | Purpose | Status Codes |
|---|---|---|---|
| `GET` | `/api/health` | Service health, dataset/assembly/PINN/registry diagnostics | `200` |
| `GET` | `/api/registry` | Frozen 8-entry Phase 9 model registry | `200` |
| `GET` | `/api/geometry?stride=2` | Downsampled CFD airfoil surface points & `StaticTemperature[K]` | `200`, `503` |
| `GET` | `/api/geometry/components` | Verified surface area, enclosed volume, alloy identity, tet status | `200`, `503` |
| `GET` | `/api/assembly` | Full 360° 4-row NASA EEE-HPT assembly meshes & flowpath profiles | `200`, `503` |
| `GET` | `/api/analytics` | Per-row stats, histograms, extremes, BFS hotspot clustering (`threshold_percentile`, `threshold_K`, `cluster_radius_mm`) | `200`, `422`, `503` |
| `POST` | `/api/inspect` | Full-resolution (`41×128`) nearest-node CFD lookup | `200`, `422`, `503` |
| `POST` | `/api/predict` | Single-point prediction via **Phase 9 primary** model with `ood_severity`, `units`, `model_status`, `validation_metrics` | `200`, `422`, `503` |
| `POST` | `/api/predict/batch` | Batch prediction via **Phase 9 primary** model | `200`, `422`, `503` |
| `POST` | `/api/compare` | Side-by-side comparison of nearest CFD reference node, **Phase 9 primary** model, and **experimental `ThermalPINN v2`** | `200`, `422`, `503` |
| `GET` | `/api/benchmark/summary` | Read-only Week 4 unified scientific benchmark summary (Track 1/2A/2B, variance decompositions, 36 metric rows) | `200`, `503` |
| `GET` | `/api/history` | Recent in-memory prediction history (up to 100 entries) | `200` |
| `GET` | `/api/models/status` | `ThermalPINN v2` availability, architecture, bounds, limitations + Phase 9 registry status | `200` |
| `POST` | `/api/pinn/thermal/predict` | Single-point **experimental** `ThermalPINN v2` CPU prediction | `200`, `422`, `503` |
| `GET` | `/api/pinn/thermal/surface` | `ThermalPINN v2` predictions & `|Pred - CFD|` on assembly vertices | `200`, `503` |
| `GET` | `/api/sensors/stage3/report` | Read-only validated Stage 3 NASA Anemometry audit report | `200`, `503` |
| `GET` | `/api/sensors/stage3/points` | Filtered real NASA flat-plate Anemometry coordinates (`br`, `source_kind`, `max_points`) | `200`, `422`, `503` |
| `GET` | `/api/sensors/stage3/slices` | Non-extrapolating 2D planar Delaunay slices & IR wall footprint (`br=1\|2`) | `200`, `422`, `503` |
| `GET` | `/api/roadmap/status` | Honest machine-readable status of roadmap stages 1–8 | `200` |
| `WS` | `/ws/predict` | Streaming Phase 9 prediction over WebSocket | JSON `{ok: true\|false, ...}` |

## Key Schemas

### `POST /api/predict`
Request:
```json
{"blade_row": "Stator_1", "task": "interpolation", "x_m": 6.325, "y_m": -0.025, "z_m": 0.345}
```
Response fields include `blade_row`, `task`, `selected_model`, `model_status` (`"primary_validated"`), `units` (`{"coordinates": "m", "temperature": "K"}`), `temperature_K`, `nn_dist_mm`, `train_p95_spacing_mm`, `within_training_bbox`, `ood_warning`, `ood_severity` (`"in_domain" | "expected_extrapolation" | "extreme_ood"`), `warnings`, `validation_metrics`, and `scientific_scope`.

### `POST /api/compare`
Request:
```json
{"blade_row": "Rotor_1", "task": "interpolation", "x_m": 6.36, "y_m": -0.005, "z_m": 0.34, "time_s": 0.0}
```
Returns `cfd_reference`, `phase9_primary`, `pinn_v2_experimental` (explicitly `"model_status": "experimental"`), `pinn_v2_unavailable_reason`, `error_note`, and `scientific_scope`.

## Error Handling & Logging

- Invalid coordinates, unknown blade rows/tasks, empty batches, or missing required fields return HTTP `422`.
- Missing/corrupt artifacts or unavailable checkpoints return HTTP `503` (never silently falls back to a different model).
- Structured key-value startup and per-request latency logs are emitted via logger `aerotwin.api`.
