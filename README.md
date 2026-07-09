# AI Verification & Validation (V&V) Dashboard

An automated pipeline that runs 17 V&V modules (criticality, risk, data/model
validation, safety, security, privacy, robustness, deployment, metrics, …)
against an uploaded AI/ML model and renders the results in a React dashboard.
An AI (Gemini) layer produces a fully dynamic executive summary and a precise,
downloadable remediation report.

## Project Architecture

### 1. Client-Side Persistence
To protect data privacy and minimize server overhead, the dashboard stores all **AI models, datasets, and run histories client-side** in the browser using **IndexedDB**. 
- Uploaded files are sent to the backend temporarily for pipeline execution and are **automatically deleted** from the server's disk immediately after execution finishes (regardless of success or failure).
- Executive summaries and reports are cached per system/run in the browser's local state, allowing instant history navigation without re-fetching or leaking state between runs.

### 2. Inference-Only V&V (High Performance)
The validation pipeline operates entirely on **pretrained models** (`.joblib`, `.pkl`, or `.onnx`). 
- It **never retrains** or fits models during verification.
- Replaced cross-validation retraining with stability, determinism, and prediction confidence statistics.
- Validation checks run in **seconds** even on large datasets (~300,000 rows).

---

## Project Structure

```
ai-vnv/
├── backend/        Flask API + pipeline (api_server.py, gemini_service.py,
│   ├── modules/    the 17 V&V modules + orchestrator
│   └── rtm/        requirements traceability matrices (per domain)
├── frontend/       React + Vite dashboard (persists configurations and blobs in IndexedDB)
├── data/           bundled demo models & datasets (do not delete)
├── outputs/        runtime pipeline outputs (git-ignored, cleaned up after run)
└── uploads/        temporary upload folder (git-ignored, automatically cleaned up)
```

---

## Requirements

- Python 3.11+
- Node.js 18+ (only needed to build the frontend)

## Setup

```bash
# 1. Backend deps
pip install -r requirements.txt

# 2. Environment
cp .env.example .env          # then add your GEMINI_API_KEY

# 3. Frontend build (produces frontend/dist, served by the API in production)
cd frontend
npm install
npm run build
cd ..
```

## Run (production)

```bash
python backend/api_server.py
```

Then open <http://localhost:5000>. The Flask server serves both the API and the
built React app. Configure with env vars: `HOST`, `PORT`, `FLASK_DEBUG`,
`GEMINI_API_KEY`, `GEMINI_MODEL`.

## Run (development)

Run the Flask API and the Vite dev server (with hot reload) separately:

```bash
python backend/api_server.py         # terminal 1  (API on :5000)
cd frontend && npm run dev           # terminal 2  (UI on :5173, proxies /api)
```

---

## Demo Models

Two ready-to-run demos ship with the project in `data/`:

- **Cyber Threat Detection** — `data/cyber_rf_model.joblib` + `data/cyber_test_data.csv`
- **Loan Approval** — `data/loan_approval_model.joblib` + `data/loan_test_data.csv`

Use the **Demo 1 / Demo 2** buttons on the upload screen to execute a run immediately.

---

## Key Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/upload` | `POST` | Upload model + dataset, cache to IndexedDB, run pipeline (temporary files are deleted afterwards) |
| `/api/run_demo`, `/api/run_demo2` | `POST` | Run a bundled demo pipeline |
| `/api/run` | `POST` | Run the full pipeline, or a single module (plus its dependencies) |
| `/api/events` | `GET` | Server-Sent Events stream of live pipeline progress |
| `/api/summary` | `GET` | Gemini-generated dynamic executive summary for the latest run |
| `/api/report/download?format=...` | `GET` | Download remediation report for the latest run |
| `/api/report/generate?format=...` | `POST` | Build and return a remediation report from submitted run data (used for history navigation) |

The AI summary and remediation report require `GEMINI_API_KEY`; everything else works without it.
