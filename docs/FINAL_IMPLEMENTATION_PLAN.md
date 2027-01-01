# AeroTwin — Final Implementation Plan (Phase A → Approval Gate)

> **Status:** **AWAITING USER APPROVAL** — No code, checkpoints, datasets, or existing validation results will be modified until this plan is approved.

Because the repository (HEAD `2151fa7`) already completes data ingestion, Phase 5/7/8/9 checkpoints, `validation/run_unified_benchmark.py`, Stages 2–5.3 physics/FEM, Stage 3 real flat-plate sensor integration, the FastAPI backend, the React/Three.js dashboard, and Render/Vercel configs, this plan focuses **strictly on closing genuine remaining gaps** without rebuilding working components or retraining/modifying any models.

---

## Scope & Execution Order

### Step 1 — Phase B Confirmation (No Retraining, No Overwrites)
- **Action:** Verify SHA-256 / integrity of existing `results/validation/unified_benchmark_summary.json`, `unified_benchmark_summary.csv`, `unified_benchmark_predictions.csv`, and `docs/WEEK4_SCIENTIFIC_VALIDATION.md`. Do **not** regenerate or overwrite existing benchmark outputs unless an integrity issue is found.
- **Files:** Read-only check on `validation/run_unified_benchmark.py`, `results/validation/*`, `docs/WEEK4_SCIENTIFIC_VALIDATION.md`.
- **Verification:** Confirm all 4 models (`ThermalPINN_v2`, Phase 9 KNN, Phase 9 MLP, `Row_Mean_Baseline`), both tracks (`Benchmark A`, `Benchmark B` + Track 2B diagnostic), and negative-`R²` root-cause metrics are consistent and complete.

### Step 2 — Phase C: Inference, Registry & OOD Hardening
- **Action:** Tighten `backend/app/services/inference.py` without changing `FROZEN_SELECTION` or any checkpoint:
  - Always emit clear bbox warning when `outside_bbox` is true (both `interpolation` and `extrapolation`).
  - Add structured `ood_severity`: `"in_domain"`, `"expected_extrapolation"`, or `"extreme_ood"` (clearly distinguishing held-out extrapolation from extreme out-of-domain queries).
  - Return explicit `units: {"coordinates": "m", "temperature": "K"}` and `model_status: "primary_validated"` fields on `/api/predict` and `/api/predict/batch`.
  - Keep `ThermalPINN v2` explicitly tagged `model_status: "experimental"`.
- **Add `backend/tests/conftest.py`:** Ensure `python -m pytest backend/tests/` runs cleanly from the repository root without requiring manual `PYTHONPATH=backend`.
- **Files modified/created:**
  - `backend/app/services/inference.py`
  - `backend/app/main.py` (pass through new response fields backwards-compatibly)
  - `backend/tests/conftest.py`
  - `backend/tests/test_final_inference_and_api.py` (new comprehensive tests for all 8 combinations, OOD severities, invalid/missing features, and error codes)
- **Verification:** All 8 `(blade_row, task)` registry combinations match `checkpoints/phase9/aerotwin_model_registry_phase9.json` and handle `in_domain`, `expected_extrapolation`, `extreme_ood`, and invalid inputs properly.

### Step 3 — Phase D: Physics Verification (Read-Only Check + Documentation)
- **Action:** Preserve existing verified physics modules (`src/physics/*` and `backend/app/physics/*`, including Stage 5.2/5.3 FEM). Verify `tests/` (`40/40` pass) and confirm no overstated Navier–Stokes / CHT / turbine-stress claims leak into API responses or docs.
- **Files:** Read-only check; findings captured in `docs/FINAL_SYSTEM_ARCHITECTURE.md` and `docs/KNOWN_LIMITATIONS.md`.
- **Verification:** `python -m pytest tests/ -v` passes completely; units, residuals, and scope boundaries are accurately documented.

### Step 4 — Phase E: FastAPI Backend Completion
- **Action:** Make targeted, backwards-compatible additions to `backend/app/main.py`:
  - Add structured startup & request logging (Python `logging`, JSON/key-value friendly format, zero secrets logged).
  - Add `GET /api/benchmark/summary` (read-only endpoint serving verified `results/validation/unified_benchmark_summary.json`; `503` if missing/corrupt).
  - Add `POST /api/compare` (compares nearest CFD reference node + **Phase 9 primary prediction** + **experimental `ThermalPINN v2` prediction**, returning absolute errors, units, OOD flags, and explicit scope labels; fails gracefully if PINN is unavailable).
  - Update `GET /api/roadmap/status` so stage metadata accurately reflects Stages 3, 4, 5/5.2/5.3, and honest deployment status (`pending_live_verification` until live URLs are verified).
- **Files modified/created:**
  - `backend/app/main.py`
  - `backend/app/services/benchmark_service.py` (new small read-only loader for `unified_benchmark_summary.json`)
  - `backend/tests/test_final_inference_and_api.py`
- **Verification:** OpenAPI schema valid, Pydantic validation returns `422` on bad inputs, missing artifacts return `503`, zero repeated model loads per request.

### Step 5 — Phase F & G: Frontend Dashboard Integration & Sensor Label Audit
- **Action:** Make minimal, high-value updates to `frontend/` preserving the existing UI design and both workspaces:
  - Wire `frontend/src/services/api.ts` & `frontend/src/types/aerotwin.ts` to `GET /api/benchmark/summary` and `POST /api/compare`.
  - Update the **Performance** page in `frontend/src/App.tsx` to display live verified Track 1 / Track 2A / Track 2B metrics from `/api/benchmark/summary` (instead of relying only on hard-coded prose), with clear Phase 9 primary vs `ThermalPINN v2` experimental badges and negative per-row `R²` root-cause disclosure.
  - Ensure **Predict** page shows the explicit `ood_severity` badge (`in_domain` / `expected_extrapolation` / `extreme_ood`), units (`K`), and side-by-side Phase 9 vs experimental `ThermalPINN v2` comparison.
  - Audit `SensorIntegrationView.tsx` and `FlatPlateSensorScene.tsx` to confirm real NASA flat-plate Anemometry data (`10,995` obs) is clearly separated from rotating HPT blades and no simulated data is mislabelled as real hardware sensors.
  - Add minimal `frontend` TypeScript/build check script (keep existing dependencies lean; add `"typecheck": "tsc --noEmit"` and `"lint"` check without pulling bloated toolchains unless desired — or clarify ESLint preference at approval).
- **Files modified:**
  - `frontend/src/types/aerotwin.ts`
  - `frontend/src/services/api.ts`
  - `frontend/src/App.tsx`
  - `frontend/package.json`
- **Verification:** `npx tsc --noEmit && npm run build` exits `0`; verify API wiring against a live local `uvicorn` backend.

### Step 6 — Phase H: Complete Verification & End-to-End Check
- **Action:**
  - Run `python -m pytest tests/ backend/tests/ -v` (from repo root, verifying `conftest.py` fixes root-level collection).
  - Run `cd frontend && npm run build` (and `npx tsc --noEmit`).
  - Run a local end-to-end smoke test against live `uvicorn` (`GET /api/health`, `/api/registry`, `/api/assembly`, `/api/benchmark/summary`, `/api/models/status`, `/api/sensors/stage3/report`, `POST /api/predict` for all 8 `(row, task)` pairs, `POST /api/compare`, `POST /api/pinn/thermal/predict`, `GET /api/pinn/thermal/surface`, `WebSocket /ws/predict`).
  - Record exact timings, pass/fail counts, and any skipped tests in `docs/FINAL_TEST_REPORT.md`.

### Step 7 — Phase I: Deployment Readiness & Production Verification
- **Action:**
  - Verify `render.yaml`, `backend/requirements-prod.txt`, `frontend/vercel.json`, and `frontend/.env.example` contain zero hardcoded localhost URLs in production configs and zero exposed secrets.
  - **External dependency:** Creating/deploying Render and Vercel services requires the user's cloud accounts and credentials. Once the user provides the live Render and Vercel URLs (or deploys via `docs/DEPLOYMENT_GUIDE.md`), execute live production smoke tests against both URLs and record verified evidence. If live URLs are not provided, explicitly mark live production deployment as **Pending User Cloud Deployment / Unverified** (never claimed as complete).

### Step 8 — Phase J: Final Delivery Documentation & Git Release
- **Create:**
  - `docs/FINAL_SYSTEM_ARCHITECTURE.md`
  - `docs/API_DOCUMENTATION.md`
  - `docs/DEPLOYMENT_GUIDE.md` *(comprehensive guide aligned with `docs/DEPLOYMENT.md`)*
  - `docs/FINAL_TEST_REPORT.md`
  - `docs/KNOWN_LIMITATIONS.md`
- **Update:**
  - `README.md` (all 16 requested sections + verified links + honest scientific scope & deployment status)
  - `PROGRESS.md`
- **Git:**
  - Keep `notebooks/AeroTwin_Fluid_Thermal_PINN_Training.ipynb` untouched unless the user instructs otherwise.
  - Verify zero checkpoints, datasets, or Stage 4/5.2/5.3 artifacts were modified.
  - Commit in logical commits on `main` (e.g., `fix: improve model inference and OOD validation`, `feat: add benchmark summary and comparison endpoints`, `feat: integrate verified benchmark and OOD UI in dashboard`, `test: add final backend verification suite`, `docs: complete AeroTwin final delivery documentation`) and push to `origin/main`.

---

## Decisions Needed From You Before Implementation

1. **Approve scope:** Proceed with Steps 1–8 above (building cleanly on HEAD `2151fa7` without overwriting existing Week 4 benchmark outputs or checkpoints)?
2. **Optional `TurbineScene.tsx`:** Keep as legacy archival file or ignore (default: keep untouched)?
3. **Frontend linting:** Use strict `tsc --noEmit` check (zero new npm packages) or install ESLint?
4. **Live Render / Vercel URLs:** Do you already have deployed Render/Vercel URLs for Phase I live verification, or should we complete local verification + deployment guide and mark live cloud verification pending your deploy?
5. **Pre-existing dirty notebook:** Leave `notebooks/AeroTwin_Fluid_Thermal_PINN_Training.ipynb` untouched and unstaged (recommended)?
