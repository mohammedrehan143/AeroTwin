"""AeroTwin Phase 10 FastAPI application."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.services.geometry_metadata import build_component_geometry_metadata
from app.services.inference import AeroTwinInferenceService
from app.services.pinn_thermal_service import PinnThermalService
from app.services.sensor_report import (
    load_stage3_sensor_points,
    load_stage3_sensor_report,
    load_stage3_sensor_slices,
)

settings = Settings.from_env()
service = AeroTwinInferenceService(settings)
pinn_service = PinnThermalService(settings.checkpoint_dir / "aerotwin_pinn_v2_checkpoint.pt")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.initialize()
    pinn_service.initialize(clean_df=service.clean_df)
    yield


app = FastAPI(
    title="AeroTwin Digital Twin API",
    description="Task-aware steady-state CFD surface StaticTemperature[K] surrogate API (Phase 9/10).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SinglePredictRequest(BaseModel):
    blade_row: Literal["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]
    task: Literal["interpolation", "extrapolation"]
    x_m: float = Field(..., description="Axial coordinate in metres")
    y_m: float = Field(..., description="Tangential coordinate in metres")
    z_m: float = Field(..., description="Radial coordinate in metres")


class BatchPredictRequest(BaseModel):
    blade_row: Literal["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]
    task: Literal["interpolation", "extrapolation"]
    coordinates_m: list[list[float]] = Field(..., min_length=1, description="List of [x_m, y_m, z_m] coordinates in metres")


@app.get("/api/health")
def health() -> dict:
    model_status = {
        task: {row: art["available"] for row, art in rows.items()}
        for task, rows in service.artifacts.items()
    }
    return {
        "status": "ok",
        "version": app.version,
        "dataset_loaded": service.clean_df is not None and len(service.clean_df) > 0,
        "assembly_cache_available": settings.assembly_cache_path.exists(),
        "assembly_source": service.assembly_source,
        "pinn_v2_available": bool(pinn_service.available),
        "registry_loaded_from_file": service.registry_from_file,
        "registry_path": str(settings.registry_path),
        "models_available": model_status,
        "scientific_scope": "Experimental steady-state CFD surface StaticTemperature[K] surrogate.",
    }


@app.get("/api/registry")
def get_registry() -> dict:
    return {
        "registry_from_file": service.registry_from_file,
        "entries": service.registry,
    }


@app.get("/api/geometry")
def get_geometry(stride: int = 2) -> dict:
    if service.clean_df is None:
        raise HTTPException(status_code=503, detail="Surface dataset not loaded.")
    return service.get_geometry(stride=stride)


class InspectRequest(BaseModel):
    blade_row: Literal["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]
    x_m: float = Field(..., description="Axial coordinate in metres")
    y_m: float = Field(..., description="Tangential coordinate in metres")
    z_m: float = Field(..., description="Radial coordinate in metres")


class PinnThermalPredictRequest(BaseModel):
    blade_row: Literal["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"] | None = None
    x_m: float = Field(..., description="Axial coordinate in metres")
    y_m: float = Field(..., description="Tangential coordinate in metres")
    z_m: float = Field(..., description="Radial coordinate in metres")
    time_s: float = Field(0.0, description="Physical time in seconds (steady-state training regime: 0.0)")


@app.get("/api/assembly")
def get_assembly() -> dict:
    try:
        return service.get_assembly()
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/analytics")
def get_analytics(
    threshold_percentile: float = 98.0,
    threshold_K: float | None = None,
    cluster_radius_mm: float = 4.0,
) -> dict:
    if service.analytics_engine is None:
        raise HTTPException(status_code=503, detail="Thermal analytics engine not initialized.")
    try:
        return service.analytics_engine.compute_analytics(
            threshold_percentile=threshold_percentile,
            threshold_k=threshold_K,
            cluster_radius_mm=cluster_radius_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/inspect")
def inspect_node(req: InspectRequest) -> dict:
    if service.analytics_engine is None:
        raise HTTPException(status_code=503, detail="Thermal analytics engine not initialized.")
    try:
        return service.analytics_engine.inspect_nearest_node(
            req.blade_row, req.x_m, req.y_m, req.z_m
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/predict")
def predict_single(req: SinglePredictRequest) -> dict:
    try:
        res = service.predict([req.x_m, req.y_m, req.z_m], req.blade_row, req.task)
        return {
            "blade_row": res["blade_row"],
            "task": res["task"],
            "selected_model": res["selected_model"],
            "temperature_K": res["predictions_K"][0],
            "nn_dist_mm": res["nn_dist_mm"][0],
            "train_p95_spacing_mm": res["train_p95_spacing_mm"],
            "within_training_bbox": res["within_training_bbox"][0],
            "ood_warning": res["ood_warning"],
            "warnings": res["warnings"],
            "scientific_scope": res["scientific_scope"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/predict/batch")
def predict_batch(req: BatchPredictRequest) -> dict:
    try:
        return service.predict(req.coordinates_m, req.blade_row, req.task)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/history")
def get_history() -> dict:
    return {"items": service.history}


@app.get("/api/geometry/components")
def get_geometry_components() -> dict:
    """Verified surface area, enclosed volume, alloy identity, and tet status per blade row."""
    try:
        assembly = service.get_assembly()
        return build_component_geometry_metadata(
            project_root=settings.project_root,
            assembly_cache_path=settings.assembly_cache_path,
            assembly=assembly,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/sensors/stage3/report")
def get_stage3_sensor_report() -> dict:
    """Read-only endpoint serving the validated Stage 3 NASA sensor integration report."""
    try:
        return load_stage3_sensor_report(settings.project_root)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Stage 3 sensor audit report is unavailable.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Stage 3 sensor audit report failed schema validation: {exc}",
        ) from exc


@app.get("/api/sensors/stage3/points")
def get_stage3_sensor_points(
    br: str = "all",
    source_kind: str = "all",
    max_points: int = 3000,
) -> dict:
    """Read-only real NASA flat-plate Anemometry 3D coordinates (NOT turbine geometry)."""
    try:
        return load_stage3_sensor_points(
            project_root=settings.project_root,
            br=br,
            source_kind=source_kind,
            max_points=max_points,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/sensors/stage3/slices")
def get_stage3_sensor_slices(br: str = "1") -> dict:
    """Read-only non-extrapolating 2D planar theta slices & real IR wall footprint."""
    try:
        return load_stage3_sensor_slices(project_root=settings.project_root, br=br)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/models/status")
def get_models_status() -> dict:
    return pinn_service.get_status(
        phase9_registry_loaded=service.registry_from_file,
        phase9_entry_count=len(service.registry),
    )


@app.post("/api/pinn/thermal/predict")
def predict_pinn_thermal(req: PinnThermalPredictRequest) -> dict:
    try:
        return pinn_service.predict(
            x_m=req.x_m,
            y_m=req.y_m,
            z_m=req.z_m,
            time_s=req.time_s,
            blade_row=req.blade_row,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/pinn/thermal/surface")
def get_pinn_thermal_surface() -> dict:
    try:
        assembly = service.get_assembly()
        return pinn_service.predict_batch_surface(assembly)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/roadmap/status")
def get_roadmap_status() -> dict:
    """Honest machine-readable status of AeroTwin roadmap stages 1-8."""
    return {
        "scientific_scope": (
            "Live inference models predict steady-state adiabatic gas-phase CFD surface "
            "StaticTemperature[K] only. Physics engines for Stages 2-5 are analytically "
            "verified in src/ but lack real volumetric CFD, sensor, solid-mesh, and FEA datasets."
        ),
        "stages": [
            {"stage": 1, "name": "Existing Foundation", "status": "complete"},
            {"stage": 2, "name": "Physics-Informed Fluid and Thermal Modelling", "status": "partially_complete", "module": "src/physics/fluid_thermal.py"},
            {"stage": 3, "name": "Real Sensor Data Integration", "status": "partially_complete", "module": "src/data/sensor_pipeline.py"},
            {"stage": 4, "name": "3D Solid Blade Thermal Modelling", "status": "partially_complete", "module": "src/physics/solid_thermal.py"},
            {"stage": 5, "name": "Thermal Stress Analysis", "status": "partially_complete", "module": "src/physics/thermoelasticity.py"},
            {"stage": 6, "name": "Digital Twin Dashboard Integration", "status": "partially_complete"},
            {"stage": 7, "name": "Real-Time Inference & Performance Validation", "status": "partially_complete", "endpoint": "/ws/predict"},
            {"stage": 8, "name": "Final Deployment & Release", "status": "release_prep_complete_local"},
        ],
    }


@app.websocket("/ws/predict")
async def ws_predict(websocket: WebSocket):
    """Stage 7 streaming inference over WebSocket using validated Phase 9 models."""
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            try:
                blade_row = payload["blade_row"]
                task = payload["task"]
                x_m = float(payload["x_m"])
                y_m = float(payload["y_m"])
                z_m = float(payload["z_m"])
                res = service.predict([x_m, y_m, z_m], blade_row, task)
                await websocket.send_json({
                    "ok": True,
                    "blade_row": res["blade_row"],
                    "task": res["task"],
                    "selected_model": res["selected_model"],
                    "temperature_K": res["predictions_K"][0],
                    "nn_dist_mm": res["nn_dist_mm"][0],
                    "ood_warning": res["ood_warning"],
                    "warnings": res["warnings"],
                })
            except (KeyError, TypeError, ValueError) as exc:
                await websocket.send_json({"ok": False, "error": str(exc)})
            except RuntimeError as exc:
                await websocket.send_json({"ok": False, "error": str(exc)})
    except WebSocketDisconnect:
        return
