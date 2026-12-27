# AeroTwin — Production Deployment Guide (Render + Vercel)

> **Account Notice:** Actual cloud deployment requires your own **GitHub**, **Render**, and **Vercel** accounts. No credentials are stored in this repository, and this guide does not deploy services automatically.

---

## 1. Architecture & Hosting Split

- **Backend (FastAPI + CPU PyTorch):** Deployed on **Render** from `backend/` using [render.yaml](file:///D:/agy/AeroTwin/render.yaml).
- **Frontend (React + TypeScript + Vite + Three.js):** Deployed on **Vercel** from `frontend/` using [frontend/vercel.json](file:///D:/agy/AeroTwin/frontend/vercel.json).
- **Communication:** Frontend sends HTTPS requests to `VITE_API_URL`; backend permits the exact Vercel origin via `AEROTWIN_CORS_ORIGINS`.

---

## 2. Why This Deployment Works Without Git LFS & CUDA

1. **Git LFS Fallback (`turbine_assembly_cache.json`):** `EEE-HPT-2_Stage.zip` and `EEE_Files.zip` are tracked via Git LFS and may appear as tiny pointer files on Render. The backend automatically prefers a valid `EEE-HPT-2_Stage.zip` when available and falls back cleanly to the committed non-LFS cache `data/processed/turbine_assembly_cache.json` (`179 KB`) — identical geometry and temperatures, reported via `assembly_source`.
2. **CPU-Only PyTorch (`backend/requirements-prod.txt`):** Uses `--extra-index-url https://download.pytorch.org/whl/cpu` and pins `torch==2.1.2+cpu` so Render installs the lightweight CPU wheel instead of ~2.5 GB of CUDA libraries. `backend/requirements.txt` remains untouched for local dev/pytest.
3. **Cold Starts:** Render free-tier web services sleep after inactivity and can take ~30–60 seconds to wake on the first request. The dashboard displays a concise cold-start loading banner and a **Retry** button.

---

## 3. Step 1 — Push Repository to GitHub

When you are ready to publish your local release commits:

```powershell
git push origin main
```

Confirm on GitHub that these files are present:
- `render.yaml`
- `backend/requirements-prod.txt`
- `data/processed/eee_hpt_airfoil_surface_clean.csv`
- `data/processed/turbine_assembly_cache.json`
- `checkpoints/aerotwin_pinn_v2_checkpoint.pt`
- `checkpoints/phase5_per_row/p7_bmB_extrap_Rotor_1_mlp.pt`
- `checkpoints/phase9/aerotwin_model_registry_phase9.json`
- `frontend/vercel.json`

---

## 4. Step 2 — Deploy Backend on Render

1. Sign in to [Render](https://dashboard.render.com/) and choose **New → Blueprint** (reads `render.yaml`) or **New → Web Service** connected to `mohammedrehan143/AeroTwin`.
2. If creating manually, set:
   - **Runtime:** Python 3 (`PYTHON_VERSION=3.11.7`)
   - **Root Directory:** `backend`
   - **Build Command:** `pip install --upgrade pip && pip install -r requirements-prod.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/api/health`
3. Environment variables:

| Variable | Required | Value |
|---|---|---|
| `PYTHON_VERSION` | Yes | `3.11.7` |
| `AEROTWIN_ROOT` | Yes | `..` *(points to repo root from `backend/`)* |
| `AEROTWIN_CORS_ORIGINS` | Yes | `https://<your-project>.vercel.app` *(comma-separated if adding preview/local origins; never `*`)* |
| `AEROTWIN_REGISTRY_PATH` | Optional | Defaults to `<AEROTWIN_ROOT>/checkpoints/phase9/aerotwin_model_registry_phase9.json` |
| `AEROTWIN_CHECKPOINT_DIR` | Optional | Defaults to `<AEROTWIN_ROOT>/checkpoints` |
| `AEROTWIN_DATA_PATH` | Optional | Defaults to `<AEROTWIN_ROOT>/EEE-HPT-2_Stage.zip` |
| `AEROTWIN_PROCESSED_CSV` | Optional | Defaults to `<AEROTWIN_ROOT>/data/processed/eee_hpt_airfoil_surface_clean.csv` |
| `AEROTWIN_ASSEMBLY_CACHE` | Optional | Defaults to `<AEROTWIN_ROOT>/data/processed/turbine_assembly_cache.json` |

4. Deploy and record your live backend URL (e.g., `https://aerotwin-backend.onrender.com`).

---

## 5. Step 3 — Deploy Frontend on Vercel

1. Sign in to [Vercel](https://vercel.com/) and choose **Add New → Project**, importing `mohammedrehan143/AeroTwin`.
2. Configure:
   - **Framework Preset:** Vite
   - **Root Directory:** `frontend`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
3. Environment variables:

| Variable | Required | Value |
|---|---|---|
| `VITE_API_URL` | Yes | `https://aerotwin-backend.onrender.com` *(no trailing slash needed, stripped automatically)* |

4. Deploy and record your live frontend URL (e.g., `https://aerotwin.vercel.app`).
5. **Update Render CORS:** Go back to Render → `aerotwin-backend` → **Environment**, set `AEROTWIN_CORS_ORIGINS` to your exact Vercel URL (e.g., `https://aerotwin.vercel.app`), and let Render redeploy.

---

## 6. Post-Deployment Smoke-Test Checklist

Replace `<BACKEND>` with your Render URL:

1. `GET <BACKEND>/api/health` → `200`, `status: "ok"`, `dataset_loaded: true`, `assembly_cache_available: true`, `pinn_v2_available: true`, `registry_loaded_from_file: true`.
2. `GET <BACKEND>/api/assembly` → `200`, `assembly_source: "json_cache"` (or `"zip_archive"` if LFS enabled), 4 blade rows present.
3. `GET <BACKEND>/api/analytics` → `200`, `hotspot_regions_total: 7`, `global_hottest_point.T_K: 1588.298`.
4. `POST <BACKEND>/api/predict` with `{"blade_row":"Stator_1","task":"interpolation","x_m":6.325,"y_m":-0.025,"z_m":0.345}` → `200`, `selected_model: "5-NN"`.
5. `POST <BACKEND>/api/pinn/thermal/predict` with `{"blade_row":"Stator_1","x_m":6.325,"y_m":-0.025,"z_m":0.345,"time_s":0.0}` → `200`, `model_version: "v2"`.
6. `GET <BACKEND>/api/models/status` → `200`, `pinn_v2.available: true`, `phase9_registry.entry_count: 8`.
7. `GET <BACKEND>/api/pinn/thermal/surface` → `200`, 4 rows matching assembly vertex counts.
8. Open Vercel URL in a browser and confirm: 3D assembly renders, **Actual CFD / PINN v2 Predicted / Absolute Error** modes switch cleanly, click-to-inspect works, **Temperature Prediction** and **Model Performance** load with zero CORS errors.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| CORS error in browser console | `AEROTWIN_CORS_ORIGINS` missing exact Vercel origin | Set `AEROTWIN_CORS_ORIGINS=https://<your-app>.vercel.app` (exact scheme, no trailing slash) and redeploy Render. |
| `503` on `/api/assembly` | Missing ZIP **and** missing/corrupt JSON cache | Verify `data/processed/turbine_assembly_cache.json` exists in repo and `AEROTWIN_ROOT=..`. |
| Render build runs out of memory/disk | Plain `torch` pulled CUDA wheels | Confirm build command installs `requirements-prod.txt` (with CPU index URL). |
| Frontend requests hit Vercel URL `/api/...` | `VITE_API_URL` unset at build time | Set `VITE_API_URL` in Vercel Project Settings and **trigger a new build** (Vite embeds env vars at build time). |
| Slow first page load | Render free-tier cold start | Wait ~30–60 s and click **Retry** if the initial request timed out. |
