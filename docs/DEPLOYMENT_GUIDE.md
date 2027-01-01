# AeroTwin — Deployment Guide (Render + Vercel)

> **Live Cloud Status:** Production configuration files are verified locally, and the frontend production bundle builds cleanly. **Live Render and Vercel deployment verification is currently pending** because cloud accounts and deployed service URLs are not available in this local environment. Do not treat deployment as verified until Section 5 passes against real public HTTPS URLs.

See also [DEPLOYMENT.md](DEPLOYMENT.md) for the original step-by-step troubleshooting reference.

## 1. Hosting Architecture

- **Backend:** Render Web Service (`render.yaml`, `rootDir: backend`, `requirements-prod.txt` pinned to `torch==2.1.2+cpu`, health check `/api/health`).
- **Frontend:** Vercel static Vite site (`frontend/vercel.json`, `npm run build` -> `dist/`, SPA rewrite to `/index.html`).
- **Zero Git LFS requirement on Render:** Backend automatically falls back to `data/processed/turbine_assembly_cache.json` (`179 KB`) when `EEE-HPT-2_Stage.zip` is an LFS pointer.

## 2. Backend Environment Variables (Render)

| Variable | Value |
|---|---|
| `PYTHON_VERSION` | `3.11.7` |
| `AEROTWIN_ROOT` | `..` |
| `AEROTWIN_CORS_ORIGINS` | `https://<your-vercel-app>.vercel.app` (exact origin, no wildcard `*`) |

Optional overrides default relative to `AEROTWIN_ROOT`: `AEROTWIN_REGISTRY_PATH`, `AEROTWIN_CHECKPOINT_DIR`, `AEROTWIN_DATA_PATH`, `AEROTWIN_PROCESSED_CSV`, `AEROTWIN_ASSEMBLY_CACHE`.

## 3. Frontend Environment Variables (Vercel)

| Variable | Value |
|---|---|
| `VITE_API_URL` | `https://<your-render-service>.onrender.com` (no trailing slash; baked in at build time) |

## 4. Production Config Safety Check (Verified Locally)

- No hardcoded `localhost` URLs in `render.yaml`, `frontend/vercel.json`, or `frontend/src/`.
- No secrets committed to the repository.
- `backend/requirements-prod.txt` installs CPU-only PyTorch (`torch==2.1.2+cpu`) and excludes test-only packages.
- `frontend/vite.config.ts` uses `process.env.VITE_API_URL || "http://127.0.0.1:8000"` strictly for local Vite dev proxy.

## 5. Post-Deploy Production Verification Checklist

Replace `<BACKEND>` and `<FRONTEND>` with your live URLs:

1. `GET <BACKEND>/api/health` → `200`, `status: "ok"`, `registry_loaded_from_file: true`, `pinn_v2_available: true`.
2. `GET <BACKEND>/api/registry` → `200`, `8` entries.
3. `GET <BACKEND>/api/benchmark/summary` → `200`, `36` metric rows.
4. `POST <BACKEND>/api/predict` & `POST <BACKEND>/api/compare` → `200` with `units`, `model_status`, `ood_severity`.
5. `GET <BACKEND>/api/assembly`, `/api/analytics`, `/api/pinn/thermal/surface`, `/api/sensors/stage3/report` → `200`.
6. Open `<FRONTEND>` in a fresh browser session and verify:
   - 3D turbine assembly renders with zero console/CORS errors.
   - All 4 blade rows switch cleanly across Actual CFD / PINN v2 Predicted / `|Error|` modes.
   - Predict page returns Phase 9 output + OOD severity badge + side-by-side comparison table.
   - Performance page renders the live unified benchmark table from `/api/benchmark/summary`.
   - Flat-Plate Sensor Rig workspace renders Stage 3 Anemometry points cleanly.
