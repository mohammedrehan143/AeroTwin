"""AeroTwin Phase 10 FastAPI application."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.services.benchmark_service import load_unified_benchmark_summary
from app.services.geometry_metadata import build_component_geometry_metadata
from app.services.inference import AeroTwinInferenceService
from app.services.pinn_thermal_service import PinnThermalService
from app.services.roadmap_artifacts import (
    load_stage4_summary,
    load_stage5_field_surface,
    load_stage5_summary,
    load_stage7_performance,
)
from app.services.sensor_report import (
    load_stage3_sensor_points,
    load_stage3_sensor_report,
    load_stage3_sensor_slices,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s level=%(levelname)s logger=%(name)s %(message)s",
)
logger = logging.getLogger("aerotwin.api")

settings = Settings.from_env()
service = AeroTwinInferenceService(settings)
pinn_service = PinnThermalService(settings.checkpoint_dir / "aerotwin_pinn_v2_checkpoint.pt")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    t0 = time.perf_counter()
    service.initialize()
    pinn_service.initialize(clean_df=service.clean_df)
    logger.info(
        "event=startup registry_from_file=%s registry_entries=%d pinn_v2_available=%s elapsed_ms=%.1f",
        service.registry_from_file,
        len(service.registry),
        pinn_service.available,
        (time.perf_counter() - t0) * 1000.0,
    )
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


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "event=http_request method=%s path=%s status=%d elapsed_ms=%.1f",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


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
            "model_status": res["model_status"],
            "units": res["units"],
            "temperature_K": res["predictions_K"][0],
            "nn_dist_mm": res["nn_dist_mm"][0],
            "train_p95_spacing_mm": res["train_p95_spacing_mm"],
            "within_training_bbox": res["within_training_bbox"][0],
            "ood_warning": res["ood_warning"],
            "ood_severity": res["ood_severity"],
            "warnings": res["warnings"],
            "validation_metrics": res["validation_metrics"],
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


@app.get("/api/benchmark/summary")
def get_benchmark_summary() -> dict:
    """Read-only endpoint serving verified Week 4 unified scientific benchmark results."""
    try:
        return load_unified_benchmark_summary(settings.project_root)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"Benchmark summary invalid: {exc}") from exc


class CompareRequest(BaseModel):
    blade_row: Literal["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]
    task: Literal["interpolation", "extrapolation"] = "interpolation"
    x_m: float = Field(..., description="Axial coordinate in metres")
    y_m: float = Field(..., description="Tangential coordinate in metres")
    z_m: float = Field(..., description="Radial coordinate in metres")
    time_s: float = Field(0.0, description="Physical time in seconds (steady-state CFD: 0.0)")


@app.post("/api/compare")
def compare_models(req: CompareRequest) -> dict:
    """Compare nearest CFD reference node, Phase 9 primary model, and experimental PINN v2."""
    if service.analytics_engine is None:
        raise HTTPException(status_code=503, detail="Thermal analytics engine not initialized.")
    try:
        cfd_ref = service.analytics_engine.inspect_nearest_node(
            req.blade_row, req.x_m, req.y_m, req.z_m
        )
        p9 = service.predict([req.x_m, req.y_m, req.z_m], req.blade_row, req.task)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    cfd_temp = float(cfd_ref["temperature_K"])
    p9_temp = float(p9["predictions_K"][0])
    p9_signed = p9_temp - cfd_temp

    pinn_payload: dict | None = None
    pinn_error: str | None = None
    if pinn_service.available:
        try:
            pinn_res = pinn_service.predict(
                x_m=req.x_m,
                y_m=req.y_m,
                z_m=req.z_m,
                time_s=req.time_s,
                blade_row=req.blade_row,
            )
            pinn_temp = float(pinn_res["predicted_temperature_K"])
            pinn_signed = pinn_temp - cfd_temp
            pinn_payload = {
                "model_name": "ThermalPINN_v2",
                "model_status": "experimental",
                "predicted_temperature_K": pinn_temp,
                "signed_error_vs_cfd_K": pinn_signed,
                "abs_error_vs_cfd_K": abs(pinn_signed),
                "ood_warning": bool(pinn_res["ood_warning"]),
                "warnings": pinn_res["warnings"],
            }
        except (ValueError, RuntimeError) as exc:
            pinn_error = str(exc)
    else:
        pinn_error = pinn_service.load_error or "ThermalPINN v2 checkpoint unavailable."

    return {
        "blade_row": req.blade_row,
        "task": req.task,
        "units": {"coordinates": "m", "time": "s", "temperature": "K"},
        "query_m": {"x_m": req.x_m, "y_m": req.y_m, "z_m": req.z_m, "time_s": req.time_s},
        "cfd_reference": cfd_ref,
        "phase9_primary": {
            "selected_model": p9["selected_model"],
            "model_status": p9["model_status"],
            "predicted_temperature_K": p9_temp,
            "signed_error_vs_cfd_K": p9_signed,
            "abs_error_vs_cfd_K": abs(p9_signed),
            "nn_dist_mm": float(p9["nn_dist_mm"][0]),
            "ood_warning": bool(p9["ood_warning"]),
            "ood_severity": p9["ood_severity"],
            "warnings": p9["warnings"],
            "validation_metrics": p9["validation_metrics"],
        },
        "pinn_v2_experimental": pinn_payload,
        "pinn_v2_unavailable_reason": pinn_error,
        "error_note": (
            "Errors are computed relative to the nearest steady-state adiabatic CFD surface node "
            "(signed = prediction - CFD); query distance is reported in cfd_reference.distance_mm."
        ),
        "scientific_scope": (
            "Steady-state adiabatic gas-phase CFD surface StaticTemperature[K] comparison only; "
            "not validated solid-blade internal temperature, CHT, or stress."
        ),
    }


@app.get("/api/stage4/summary")
def get_stage4_summary() -> dict:
    """Read-only Stage 4 conformal Gmsh meshing, FEM/PINN & CHT verification summary."""
    try:
        return load_stage4_summary(settings.project_root)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/stage5/summary")
def get_stage5_summary() -> dict:
    """Read-only Stage 5.2/5.3 structural FEM verification summary (synthetic scope)."""
    try:
        return load_stage5_summary(settings.project_root)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/stage5/field/{blade_row}/{load_case}")
def get_stage5_field(blade_row: str, load_case: str) -> dict:
    """Read-only exterior boundary displacement & von Mises field (synthetic verification only)."""
    try:
        return load_stage5_field_surface(settings.project_root, blade_row, load_case)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/performance/benchmark")
def get_performance_benchmark() -> dict:
    """Read-only Stage 7 inference, HTTP, WebSocket streaming & memory benchmark."""
    try:
        return load_stage7_performance(settings.project_root)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/roadmap/status")
def get_roadmap_status() -> dict:
    """Honest machine-readable status of AeroTwin roadmap stages 1-8."""
    return {
        "scientific_scope": (
            "Live inference models predict steady-state adiabatic gas-phase CFD surface "
            "StaticTemperature[K] only. Physics/FEM engines for Stages 2, 4, and 5-5.3 are "
            "analytically verified; Stage 3 integrates real NASA flat-plate Anemometry data "
            "(0 rotating HPT blade-mounted sensors). Real turbine solid CHT/stress validation "
            "remains blocked on external alloy tables, cooling-channel CAD, and reference data."
        ),
        "stages": [
            {"stage": 1, "name": "Existing Foundation & Phase 9 Registry", "status": "complete"},
            {"stage": 2, "name": "Physics-Informed Fluid & Thermal Modelling", "status": "complete_analytical_and_flat_plate", "module": "src/physics/fluid_thermal.py"},
            {"stage": 3, "name": "Real Sensor Data Integration (Flat-Plate Anemometry)", "status": "partial_no_hpt_blade_sensors", "module": "src/data/nasa_sensor_adapter.py"},
            {"stage": 4, "name": "3D Solid Blade Conformal Meshing & CHT", "status": "partial_implementation_complete_real_cht_blocked", "module": "src/geometry/gmsh_blade_mesher.py"},
            {"stage": 5, "name": "Thermoelastic Structural FEM (5.1-5.3)", "status": "partial_analytical_complete_real_blade_blocked", "module": "backend/app/physics/structural_fem.py"},
            {"stage": 6, "name": "Digital Twin Dashboard Integration", "status": "complete_local"},
            {"stage": 7, "name": "Unified Validation & Real-Time Inference", "status": "complete_local", "endpoint": "/ws/predict"},
            {"stage": 8, "name": "Final Deployment & Release", "status": "pending_live_cloud_verification"},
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
