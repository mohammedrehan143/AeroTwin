"""Stage 7 — Real-Time Inference Latency & Memory Benchmark (CPU).

Measures ACTUAL single-point and batch-100 inference latencies (P50/P95/P99 ms)
for the existing Phase 9 KNN, SurfaceMLP3D, and experimental ThermalPINN v2 models.
Does NOT fabricate any conventional CFD runtime speedup comparison.
"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings  # noqa: E402
from app.services.inference import AeroTwinInferenceService  # noqa: E402
from app.services.pinn_thermal_service import PinnThermalService  # noqa: E402


def _bench_ms(fn, n_warmup: int = 5, n_runs: int = 60) -> dict[str, float]:
    for _ in range(n_warmup):
        fn()
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "runs": int(n_runs),
        "mean_ms": round(float(arr.mean()), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "min_ms": round(float(arr.min()), 4),
        "max_ms": round(float(arr.max()), 4),
    }


def main() -> None:
    tracemalloc.start()
    settings = Settings.from_env()
    service = AeroTwinInferenceService(settings)
    service.initialize()
    pinn = PinnThermalService(settings.checkpoint_dir / "aerotwin_pinn_v2_checkpoint.pt")
    pinn.initialize(clean_df=service.clean_df)
    _, peak_load_bytes = tracemalloc.get_traced_memory()

    sub_s1 = service.clean_df[service.clean_df["blade_row"] == "Stator_1"][["x_m", "y_m", "z_m"]].values
    sub_r1 = service.clean_df[service.clean_df["blade_row"] == "Rotor_1"][["x_m", "y_m", "z_m"]].values
    pt_s1 = sub_s1[0]
    pt_r1 = sub_r1[0]
    batch_s1 = sub_s1[:100]
    batch_r1 = sub_r1[:100]

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "torch_version": torch.__version__,
        "peak_python_traced_memory_MB": round(peak_load_bytes / (1024 ** 2), 2),
        "cfd_speedup_note": (
            "No conventional CFD solver runtime was executed or measured in this environment; "
            "therefore no CFD-vs-surrogate speedup ratio is claimed."
        ),
        "benchmarks": {
            "phase9_knn_stator1_interp_single": _bench_ms(
                lambda: service.predict(pt_s1, "Stator_1", "interpolation")
            ),
            "phase9_knn_stator1_interp_batch100": _bench_ms(
                lambda: service.predict(batch_s1, "Stator_1", "interpolation"), n_runs=40
            ),
            "phase9_mlp_rotor1_extrap_single": _bench_ms(
                lambda: service.predict(pt_r1, "Rotor_1", "extrapolation")
            ),
            "phase9_mlp_rotor1_extrap_batch100": _bench_ms(
                lambda: service.predict(batch_r1, "Rotor_1", "extrapolation"), n_runs=40
            ),
            "pinn_v2_experimental_single": _bench_ms(
                lambda: pinn.predict(float(pt_s1[0]), float(pt_s1[1]), float(pt_s1[2]), 0.0, "Stator_1")
            ),
        },
    }
    tracemalloc.stop()

    out_path = ROOT / "results" / "validation" / "inference_performance_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    for name, m in results["benchmarks"].items():
        print(f"  {name:38s} | p50={m['p50_ms']:7.3f} ms | p95={m['p95_ms']:7.3f} ms | p99={m['p99_ms']:7.3f} ms")
    print(f"  Peak Python traced memory: {results['peak_python_traced_memory_MB']:.2f} MB")


if __name__ == "__main__":
    main()
