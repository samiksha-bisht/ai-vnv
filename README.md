# DRDO AI Software Verification & Validation (V&V) Platform

An automated, end-to-end Verification & Validation platform for Artificial Intelligence and Machine Learning models, built in strict compliance with the **DRDO Guidelines for Verification & Validation of AI Software**.

The platform evaluates pretrained models across **17 specialized V&V modules** covering system criticality, risk assessment, data quality, robustness, adversarial security, safety (FMEA/hazards), privacy (DPDPA), deployment readiness, and closing V&V metrics. It features an interactive React dashboard, client-side IndexedDB caching for data privacy, and an optional Google Gemini AI remediation agent.

---

## Key Features

- **Strict DRDO Guidelines Adherence**: Implements Table 1 (Criticality Levels CL1–CL5), Table 2 (AI Module Criticality AICL_H/M/L), Table 3 (Joint V&V Rigor Matrix AIVV_C/E/N), Table 5 (Human Oversight HIL/HOL/HOOL), Tables 6–21 (Requirements, Data, Training, Model, Deployment, Robustness, Safety, and Security testing), and Tables 23–25 (Anomaly and Symptom classification).
- **Inference-Only Architecture**: Evaluates pretrained model artifacts (`.joblib`, `.pkl`) directly without retraining, delivering full pipeline results in seconds even on large datasets.
- **Client-Side Privacy (IndexedDB)**: Model and test dataset files are stored client-side in the user's browser. Files sent to the API for evaluation are processed in memory / temporary directories and immediately cleaned up after execution.
- **Dynamic AI Remediation (Gemini)**: Integrates Google Gemini to generate dynamic executive summaries and actionable step-by-step remediation plans tailored to specific failure modes.
- **Multi-Format Export**: Generates comprehensive V&V reports downloadable in Markdown, Plain Text, and PDF formats.

---

## Project Structure

```
ai-vnv/
├── backend/
│   ├── api_server.py             # Flask API server & static SPA server
│   ├── gemini_service.py         # Google Gemini AI remediation agent
│   ├── report_generator.py       # Deterministic PDF/Markdown report builder
│   ├── requirements.txt          # Python dependencies
│   ├── modules/                  # 17 DRDO V&V modules + vnv_orchestrator
│   │   ├── criticality_level_assessment_module.py
│   │   ├── ai_module_criticality_module.py
│   │   ├── vnv_rigor_level_module.py
│   │   ├── human_intervention_module.py
│   │   ├── requirement_verification_module.py
│   │   ├── requirement_validation_module.py
│   │   ├── data_validation_module.py
│   │   ├── training_validator.py
│   │   ├── model_validation_module.py
│   │   ├── deployment_readiness_validator.py
│   │   ├── robustness_module.py
│   │   ├── safety_module.py
│   │   ├── security_module.py
│   │   ├── privacy_module.py
│   │   ├── metric_generation_module.py
│   │   ├── verification_anomaly_report_module.py
│   │   ├── validation_anomaly_report_module.py
│   │   └── vnv_orchestrator.py
│   └── rtm/                      # Requirements Traceability Matrices
├── frontend/
│   ├── src/                      # React dashboard components & views
│   ├── public/                   # Static assets
│   ├── package.json              # Node.js dependencies
│   └── vite.config.js            # Vite build configuration
├── data/                         # Bundled test datasets and pretrained models
├── outputs/                      # Runtime pipeline artifacts (auto-cleaned)
├── uploads/                      # Temporary upload staging (auto-cleaned)
├── requirements.txt              # Root Python dependencies
└── README.md
```

---

## Prerequisites

Ensure you have the following installed on your machine:
- **Python**: Version `3.10` or higher (`3.11`, `3.12`, `3.14` supported)
- **Node.js**: Version `18.0.0` or higher (`npm` included)
- **Git**

---

## Step-by-Step Setup & Running Guide

### 1. Clone the Repository

```bash
git clone https://github.com/samiksha-bisht/ai-vnv.git
cd ai-vnv
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` in the project root (optional unless customizing `PORT` or adding a Gemini API key):

```bash
# Windows PowerShell
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```

> **Note**: A `GEMINI_API_KEY` is optional for standard V&V tests, but required if you want the dynamic AI executive summary and remediation roadmap. Leave it empty or commented out if you don't have one.

### 3. Install Backend Dependencies

It is recommended (optional) to use a Python virtual environment:

```bash
# Optional: Create and activate virtual environment
python -m venv venv

# Windows:
.\venv\Scripts\activate

# Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Running the Application

### Option A: Development Mode (Recommended for Local Dev)

In development mode, run the backend API server and the frontend Vite server simultaneously:

1. **Terminal 1 — Start Backend API**:
   ```bash
   python backend/api_server.py
   ```
   *The Flask API runs at `http://localhost:5000`.*

2. **Terminal 2 — Start Frontend Dev Server**:
   ```bash
   cd frontend
   npm run dev
   ```
   *Open `http://localhost:5173` in your browser. Vite automatically proxies `/api` requests to the Flask backend.*

---

### Option B: Production Mode (Single-Server Deployment)

In production mode, the React app is compiled into static assets and served directly by Flask on a single port:

1. **Build the Frontend**:
   ```bash
   cd frontend
   npm run build
   cd ..
   ```

2. **Start the Production Server**:
   ```bash
   python backend/api_server.py
   ```
   *(Or using Gunicorn on Linux: `gunicorn --chdir backend api_server:app --bind 0.0.0.0:5000 --threads 4`)*

3. **Access the Application**:
   Open **`http://localhost:5000`** in your browser.

---

## Deployment (Render.com / Cloud)

For hosting on platforms like **Render**, **Railway**, or Docker:

- **Environment**: Python 3.10+ with Node.js support
- **Build Command**:
  ```bash
  cd frontend && npm install && npm run build && cd .. && pip install -r requirements.txt
  ```
- **Start Command**:
  ```bash
  python backend/api_server.py
  ```
  *(or `gunicorn --chdir backend api_server:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`)*
- **Environment Variables**:
  - `PORT`: (Set automatically by Render/hosting provider)
  - `GEMINI_API_KEY`: *(Optional)* Your Google Gemini API Key.
  - `GEMINI_MODEL`: *(Optional, default: `gemini-3.5-flash-lite`)*

---

## Bundled Demo Scenarios

The platform includes pre-packaged models and test datasets in `data/`:

| Demo Name | Domain | Model File | Test Dataset | Target Column |
|-----------|--------|------------|--------------|---------------|
| **Indian Airlines Delay Predictor** | Aerospace | `data/airline_delay_model.joblib` | `data/airline_test_data.csv` | `flight_delay_risk` |
| **Cyber Threat Detection** | Cybersecurity | `data/cyber_rf_model.joblib` | `data/cyber_test_data.csv` | `is_malware` |
| **Loan Approval Classifier** | Financial | `data/loan_approval_model.joblib` | `data/loan_test_data.csv` | `approved` |

Click **Run Demo** on the dashboard upload screen to instantly execute the entire 17-module V&V suite on any of these systems.

---

## Key API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/data` | `GET` | Retrieve latest pipeline results and summary scores |
| `/api/metrics` | `GET` | Retrieve comprehensive DRDO V&V metrics |
| `/api/run` | `POST` | Execute full V&V pipeline or individual module |
| `/api/run_demo` | `POST` | Execute built-in Airlines Delay Demo |
| `/api/run_demo2` | `POST` | Execute Cyber Threat / Loan Approval Demo |
| `/api/upload` | `POST` | Upload custom model + dataset for verification |
| `/api/events` | `GET` | Server-Sent Events (SSE) stream for real-time progress |
| `/api/summary` | `GET` | Gemini AI-generated executive assessment |
| `/api/report/download` | `GET` | Download full remediation report (`.md`, `.txt`, `.pdf`) |

---

## License & Compliance

Designed and developed for autonomous Verification and Validation of Defense and Safety-Critical Artificial Intelligence software under the DRDO Guidelines framework.
