"""Stage 7 — Real measured HTTP, WebSocket streaming, and memory benchmark.

Preserves existing ``results/validation/inference_performance_benchmark.json``
untouched and writes ``results/validation/stage7_streaming_and_latency.json``.
Never fabricates conventional CFD solver runtimes or speedup ratios.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402


def _stats(samples_ms: list[float]) -> dict[str, Any]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "runs": int(arr.size),
        "mean_ms": round(float(arr.mean()), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "min_ms": round(float(arr.min()), 4),
        "max_ms": round(float(arr.max()), 4),
        "throughput_req_per_s": round(float(1000.0 / max(arr.mean(), 1e-9)), 2),
    }


def main() -> None:
    tracemalloc.start()
    t_boot0 = time.perf_counter()
    with TestClient(app) as client:
        boot_ms = (time.perf_counter() - t_boot0) * 1000.0
        geom = client.get("/api/geometry?stride=40").json()["rows"]

        s1 = geom["Stator_1"]
        r1 = geom["Rotor_1"]
        batch_coords = [[x, y, z] for x, y, z in zip(s1["x_m"][:100], s1["y_m"][:100], s1["z_m"][:100])]

        # Warm-up calls
        client.post("/api/predict", json={"blade_row": "Stator_1", "task": "interpolation", "x_m": s1["x_m"][0], "y_m": s1["y_m"][0], "z_m": s1["z_m"][0]})
        client.post("/api/predict", json={"blade_row": "Rotor_1", "task": "extrapolation", "x_m": r1["x_m"][0], "y_m": r1["y_m"][0], "z_m": r1["z_m"][0]})
        client.post("/api/compare", json={"blade_row": "Stator_1", "task": "interpolation", "x_m": s1["x_m"][0], "y_m": s1["y_m"][0], "z_m": s1["z_m"][0]})

        http_knn_single: list[float] = []
        for i in range(60):
            idx = i % len(s1["x_m"])
            t0 = time.perf_counter()
            resp = client.post("/api/predict", json={"blade_row": "Stator_1", "task": "interpolation", "x_m": s1["x_m"][idx], "y_m": s1["y_m"][idx], "z_m": s1["z_m"][idx]})
            assert resp.status_code == 200
            http_knn_single.append((time.perf_counter() - t0) * 1000.0)

        http_mlp_single: list[float] = []
        for i in range(60):
            idx = i % len(r1["x_m"])
            t0 = time.perf_counter()
            resp = client.post("/api/predict", json={"blade_row": "Rotor_1", "task": "extrapolation", "x_m": r1["x_m"][idx], "y_m": r1["y_m"][idx], "z_m": r1["z_m"][idx]})
            assert resp.status_code == 200
            http_mlp_single.append((time.perf_counter() - t0) * 1000.0)

        http_knn_batch100: list[float] = []
        for _ in range(30):
            t0 = time.perf_counter()
            resp = client.post("/api/predict/batch", json={"blade_row": "Stator_1", "task": "interpolation", "coordinates_m": batch_coords})
            assert resp.status_code == 200
            http_knn_batch100.append((time.perf_counter() - t0) * 1000.0)

        http_compare_single: list[float] = []
        for i in range(40):
            idx = i % len(s1["x_m"])
            t0 = time.perf_counter()
            resp = client.post("/api/compare", json={"blade_row": "Stator_1", "task": "interpolation", "x_m": s1["x_m"][idx], "y_m": s1["y_m"][idx], "z_m": s1["z_m"][idx]})
            assert resp.status_code == 200
            http_compare_single.append((time.perf_counter() - t0) * 1000.0)

        ws_stream_ms: list[float] = []
        row_names = ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2")
        with client.websocket_connect("/ws/predict") as ws:
            # Warm-up frame
            ws.send_json({"blade_row": "Stator_1", "task": "interpolation", "x_m": s1["x_m"][0], "y_m": s1["y_m"][0], "z_m": s1["z_m"][0]})
            assert ws.receive_json()["ok"] is True
            for i in range(100):
                row = row_names[i % 4]
                g = geom[row]
                idx = (i // 4) % len(g["x_m"])
                task = "interpolation" if (i % 2 == 0) else "extrapolation"
                t0 = time.perf_counter()
                ws.send_json({"blade_row": row, "task": task, "x_m": g["x_m"][idx], "y_m": g["y_m"][idx], "z_m": g["z_m"][idx]})
                out = ws.receive_json()
                assert out["ok"] is True
                ws_stream_ms.append((time.perf_counter() - t0) * 1000.0)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "Stage 7 — Real-Time HTTP & WebSocket Streaming Latency Benchmark",
        "device": "cpu",
        "transport": "FastAPI TestClient (in-process HTTP & WebSocket; excludes public internet RTT)",
        "startup_init_ms": round(boot_ms, 2),
        "peak_python_traced_memory_MB": round(peak_bytes / (1024.0 * 1024.0), 2),
        "benchmarks": {
            "http_predict_knn_stator1_interp_single": _stats(http_knn_single),
            "http_predict_mlp_rotor1_extrap_single": _stats(http_mlp_single),
            "http_predict_knn_stator1_batch100": _stats(http_knn_batch100),
            "http_compare_cfd_phase9_pinn_single": _stats(http_compare_single),
            "websocket_stream_predict_4rows_100frames": _stats(ws_stream_ms),
        },
        "cfd_speedup_note": (
            "No conventional CFD solver runtime was executed or measured in this environment; "
            "therefore no CFD-vs-surrogate speedup ratio is claimed."
        ),
    }

    out_path = REPO_ROOT / "results" / "validation" / "stage7_streaming_and_latency.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Stage 7 benchmark written to:", out_path)
    print("  startup_init_ms:", report["startup_init_ms"])
    print("  peak_python_traced_memory_MB:", report["peak_python_traced_memory_MB"])
    for k, v in report["benchmarks"].items():
        print(f"  {k}: mean={v['mean_ms']}ms p50={v['p50_ms']}ms p95={v['p95_ms']}ms ({v['throughput_req_per_s']} req/s)")


if __name__ == "__main__":
    main()
