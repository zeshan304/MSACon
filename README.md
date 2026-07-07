# MSACon — Material Strength Agent for Concrete

> **An autonomous ML lifecycle agent** that predicts concrete compressive strength, detects data drift, and optimises mix designs for minimum cost — built with [Google Agent Development Kit (ADK)](https://adk.dev/) Workflow.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Solution Overview](#solution-overview)
- [Architecture](#architecture)
- [Agent Workflow — 6 Phases](#agent-workflow--6-phases)
- [Key Technical Features](#key-technical-features)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Setup & Local Development](#setup--local-development)
- [Configuration](#configuration)
- [Running the Agent](#running-the-agent)
- [Running Tests](#running-tests)
- [Deployment (Docker / Cloud Run)](#deployment-docker--cloud-run)
- [API Reference](#api-reference)
- [A2A Protocol Support](#a2a-protocol-support)
- [Observability](#observability)

---

## Problem Statement

Concrete mix design is one of the most cost-sensitive decisions in construction engineering. The compressive strength of concrete depends on eight interacting ingredients — cement, blast-furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate, and curing age — whose relationships are highly non-linear.

Traditional approaches either:
- **Under-engineer** mixes (using conservative, expensive recipes).
- **Fail silently** when production materials drift from lab conditions.
- Require **manual expert intervention** to re-optimise when conditions change.

**MSACon** automates the entire ML lifecycle end-to-end: from raw data ingestion through model training, deployment, drift detection, automated retraining, and cost-optimal mix recommendation.

---

## Solution Overview

MSACon is a **Google ADK Workflow agent** that runs a 6-phase ML pipeline:

| Phase | Name | What it does |
|-------|------|-------------|
| 1 | **Scoping** | Captures the target strength (MPa) and sets ML quality gates (RMSE ≤ 5, R² ≥ 0.70) |
| 2 | **Data Engineering** | Loads the concrete dataset, validates schema, applies z-score normalisation |
| 3 | **Modeling** | Trains Linear Regression and Random Forest; selects the better model by R² |
| 4 | **Deployment** | Registers the serving endpoint (live URL in production, mock in local runs) |
| 5 | **Monitoring** | Runs a KS-test on the cement distribution to detect data drift; triggers retraining if needed |
| 6 | **Business Analysis** | Monte-Carlo mix optimisation → lowest-cost recipe meeting the target strength |

### The Self-Healing Loop

When Phase 5 detects statistically significant drift (p < 0.05), the agent **automatically routes back to Phase 2** to retrain on updated data — without any human intervention. The retrain is capped at one iteration to prevent infinite loops.

```
normal run:   Scoping → Data Eng → Modeling → Deployment → Monitoring → Business Analysis
drifted run:  Scoping → Data Eng → Modeling → Deployment → Monitoring ↩ Data Eng → Modeling → Deployment → Monitoring → Business Analysis
```

---

## Architecture

![MSACon System Architecture](docs/architecture.jpg)

### Component Breakdown

```
┌─────────────────────────────────────────────────────────┐
│               Google ADK Workflow Engine                 │
│                                                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│  │ Scoping  │→ │ Data Eng │→ │ Modeling │              │
│  └──────────┘  └──────────┘  └──────────┘              │
│                      ↑              ↓                    │
│               drift detected  ┌──────────┐              │
│                      └────────│Monitoring│←────────┐    │
│                               └──────────┘         │    │
│                                    ↓ no drift  ┌───┴──┐ │
│                               ┌──────────┐     │Deploy│ │
│                               │ Business │     └──────┘ │
│                               │ Analysis │              │
│                               └──────────┘              │
└─────────────────────────────────────────────────────────┘
         │                    │                   │
   ┌─────┴─────┐       ┌──────┴─────┐     ┌──────┴──────┐
   │ FastAPI   │       │    A2A     │     │OpenTelemetry│
   │  Server  │       │  Protocol  │     │ (GCP Trace) │
   └───────────┘       └────────────┘     └─────────────┘
```

### Technology Stack

| Layer | Technology |
|-------|-----------|
| Agent Framework | [Google ADK](https://adk.dev/) v2 — `Workflow` + `@node` decorators |
| ML Models | scikit-learn: `LinearRegression`, `RandomForestRegressor` |
| Drift Detection | `scipy.stats.ks_2samp` (Kolmogorov–Smirnov test) |
| Mix Optimisation | Monte-Carlo random search (500 iterations) |
| API Server | FastAPI + uvicorn |
| Agent Protocol | [A2A (Agent-to-Agent)](https://a2a-protocol.org/) |
| Observability | OpenTelemetry → Google Cloud Trace & Logging |
| Session Storage | In-memory (local) / Vertex AI Session Service (cloud) |
| Artifact Storage | In-memory (local) / Google Cloud Storage (cloud) |
| Package Manager | [uv](https://docs.astral.sh/uv/) |
| Container | Docker / Cloud Run |

---

## Agent Workflow — 6 Phases

### Phase 1: Project Scoping (`scoping_node`)

Sets the problem frame from user input:
- **Input**: `target_strength` (MPa), `drift_scenario` (`"normal"` or `"drifted"`)
- **Output**: ML quality thresholds written to session state
- **Design**: Separating scoping into its own node makes decisions visible in playground traces and allows future extension (per-project thresholds from a config service)

### Phase 2: Data Engineering (`data_engineering_node`)

Ingests and validates the raw concrete dataset:
- Validates all 8 ingredient columns are present
- Applies **z-score normalisation** per column (no data leakage — stats computed from the batch, not a pre-fitted global scaler)
- Supports synthetic drift injection for monitoring demos

### Phase 3: Model Development (`modeling_node`)

Trains two candidate regressors on an 80/20 train-test split:

| Model | Strengths |
|-------|----------|
| `LinearRegression` | Fast, interpretable, good baseline |
| `RandomForestRegressor` (50 trees) | Captures non-linear interactions between w/c ratio, age, and admixtures |

The model with the higher R² is selected. The fitted estimator is stored in a process-level dict (`TRAINED_MODELS`) keyed by session ID, since sklearn objects cannot be JSON-serialised into ADK session state.

### Phase 4: Serving & Deployment (`deployment_node`)

Registers the model serving endpoint. In local runs, this is a mock URL. In production (Cloud Run / Vertex AI), this node would call the prediction API to obtain the live endpoint.

### Phase 5: Monitoring & Drift Detection (`monitoring_node`)

Applies a **two-sample KS test** on the `cement` column distribution:
- Cement is chosen as the primary drift indicator — it is the strongest predictor of compressive strength and the first signal of supply-chain changes
- Threshold: **p < 0.05** (95% confidence of distributional shift)
- **Routing**: `drift_detected` → back to Phase 2 | `no_drift` → forward to Phase 6

### Phase 6: Business Analysis (`business_analysis_node`)

Runs Monte-Carlo optimisation to find the lowest-cost mix that still meets the target strength:
- 500 random perturbations around the dataset column-mean mix
- **Water–SP coupling rule**: each additional kg/m³ of superplasticizer allows ~2 kg/m³ water reduction (standard concrete technology practice)
- Reports baseline cost, optimised cost, and estimated savings per m³

---

## Key Technical Features

### Clever Tool & Agent Usage

1. **Deterministic ADK Workflow** — Uses `Workflow` + `Edge` with named routes for branching instead of an LLM-based router. This gives fully reproducible, auditable control flow with no prompt engineering required for routing decisions.

2. **Self-Healing Feedback Loop** — The monitoring→data_engineering back-edge (`route="drift_detected"`) implements automated model retraining as a first-class workflow feature, not an afterthought.

3. **Process-Level Model Store** — `TRAINED_MODELS: dict` bridges the gap between sklearn's non-serialisable estimators and ADK's JSON session state, with explicit cleanup in `business_analysis_node` to prevent memory leaks.

4. **Zero-Leakage Feature Scaling** — `validate_and_scale()` computes z-score statistics from the incoming batch at runtime rather than using a globally pre-fitted scaler, ensuring no information leakage between training runs.

5. **A2A Protocol** — The agent exposes a full [Agent-to-Agent](https://a2a-protocol.org/) endpoint, making it interoperable with other agents in a multi-agent system.

6. **OpenTelemetry Integration** — Built-in distributed tracing to Google Cloud Trace and structured logging to Cloud Logging for production observability.

---

## Dataset

**UCI Concrete Compressive Strength Dataset**
- **Source**: I-Cheng Yeh, "Modeling of strength of high performance concrete using artificial neural networks," *Cement and Concrete Research*, 1998.
- **Records**: 1,030 samples
- **Features** (8 inputs, all in kg/m³ except `age` in days):

| Feature | Description |
|---------|-------------|
| `cement` | Primary binding agent (highest cost) |
| `blast_furnace_slag` | Supplementary cementitious material |
| `fly_ash` | Pozzolanic additive — reduces cost and heat |
| `water` | w/c ratio is the dominant strength driver |
| `superplasticizer` | Chemical admixture for workability |
| `coarse_aggregate` | Gravel/crushed stone structural filler |
| `fine_aggregate` | Sand, fills voids between coarse particles |
| `age` | Curing age — strength increases logarithmically with time |

- **Target**: `concrete_compressive_strength` (MPa)

---

## Project Structure

```
msacon/
├── app/
│   ├── __init__.py
│   ├── agent.py              # 6-node ADK Workflow definition + all node logic
│   ├── schemas.py            # Pydantic models: input, state, per-node outputs
│   ├── utils.py              # ML utilities: load, scale, train, drift, optimise
│   ├── fast_api_app.py       # FastAPI server + A2A route registration
│   └── app_utils/
│       ├── a2a.py            # A2A protocol route attachment
│       ├── services.py       # Session & artifact service factory
│       ├── telemetry.py      # OpenTelemetry / GCP exporter setup
│       └── typing.py         # Shared type definitions (Feedback model)
├── data/
│   └── concrete_data.xlsx    # UCI concrete compressive strength dataset
├── docs/
│   └── architecture.jpg      # System architecture diagram
├── tests/
│   ├── unit/
│   │   └── test_dummy.py
│   ├── integration/
│   │   ├── test_agent.py
│   │   └── test_server_e2e.py
│   └── eval/
│       ├── datasets/
│       │   ├── README.md
│       │   └── basic-dataset.json
│       ├── eval_config.yaml
│       └── metrics.py
├── .env.example              # Environment variable template (no secrets)
├── .gitignore
├── agents-cli-manifest.yaml  # agents-cli project manifest
├── Dockerfile                # Container build for Cloud Run deployment
├── GEMINI.md                 # AI-assisted development guide
├── pyproject.toml            # Python dependencies (uv/hatchling)
└── README.md
```

---

## Setup & Local Development

### Prerequisites

| Tool | Purpose | Install |
|------|---------|---------|
| Python 3.11–3.13 | Runtime | [python.org](https://python.org) |
| `uv` | Fast Python package manager | `pip install uv` or [docs](https://docs.astral.sh/uv/getting-started/installation/) |
| `google-agents-cli` | ADK project tooling | `uv tool install google-agents-cli` |
| Google Cloud SDK | GCP services (optional for local dev) | [Install](https://cloud.google.com/sdk/docs/install) |

### 1. Clone the repository

```bash
git clone https://github.com/zeshan304/MSACon.git
cd MSACon
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set your Google Cloud project:

```env
# Option A: Vertex AI (recommended for production)
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_CLOUD_PROJECT=your-gcp-project-id
GOOGLE_CLOUD_LOCATION=global

# Option B: Google AI Studio (local dev without GCP)
# Comment out the three lines above and uncomment:
# GEMINI_API_KEY=your-api-key-here
```

> **Security note**: Never commit `.env` to version control. The file is listed in `.gitignore`. Only commit `.env.example` with placeholder values.

### 3. Install dependencies

```bash
agents-cli install
# or directly:
uv sync
```

---

## Running the Agent

### Interactive Playground (recommended for development)

```bash
agents-cli playground
```

Open [http://localhost:8000](http://localhost:8000) in your browser. Send a message like:

```json
{"target_strength": 35.0, "drift_scenario": "normal"}
```

Or to trigger the drift detection and automated retraining loop:

```json
{"target_strength": 35.0, "drift_scenario": "drifted"}
```

### ADK Web UI

```bash
uv run adk web
```

### Direct FastAPI server

```bash
uv run uvicorn app.fast_api_app:app --host 0.0.0.0 --port 8000 --reload
```

---

## Running Tests

```bash
# Unit and integration tests
uv run pytest tests/unit tests/integration -v

# With coverage
uv run pytest tests/unit tests/integration --cov=app

# Eval framework (requires GCP credentials)
agents-cli eval generate
agents-cli eval grade
```

---

## Deployment (Docker / Cloud Run)

### Build and run locally with Docker

```bash
docker build -t msacon .
docker run -p 8080:8080 \
  -e GOOGLE_CLOUD_PROJECT=your-project-id \
  -e GOOGLE_CLOUD_LOCATION=global \
  msacon
```

### Deploy to Google Cloud Run

```bash
# Authenticate
gcloud auth login
gcloud config set project your-project-id

# Deploy via agents-cli (handles Docker build + Cloud Run deployment)
agents-cli deploy
```

### Environment variables for production

| Variable | Required | Description |
|----------|----------|-------------|
| `GOOGLE_CLOUD_PROJECT` | Yes | GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | Yes | Region (e.g. `global`, `us-central1`) |
| `GOOGLE_GENAI_USE_VERTEXAI` | Yes | Set `true` for Vertex AI |
| `SESSION_SERVICE_URI` | No | Custom session store URI (default: in-memory) |
| `LOGS_BUCKET_NAME` | No | GCS bucket for telemetry logs |
| `APP_URL` | No | Public URL of the deployed service (for A2A agent card) |
| `ALLOW_ORIGINS` | No | Comma-separated CORS origins |

> See `.env.example` for a full template. **Never include actual credentials in code or committed files.**

---

## API Reference

Once the server is running, interactive API docs are available at:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

### POST `/run` — Trigger the workflow

```json
{
  "app_name": "app",
  "user_id": "user-1",
  "session_id": "session-1",
  "new_message": {
    "role": "user",
    "parts": [{"text": "{\"target_strength\": 35.0, \"drift_scenario\": \"normal\"}"}]
  }
}
```

### POST `/feedback` — Submit feedback

```json
{
  "session_id": "session-1",
  "score": 5,
  "comment": "Excellent mix optimisation result"
}
```

---

## A2A Protocol Support

MSACon implements the [Agent-to-Agent (A2A) Protocol](https://a2a-protocol.org/), enabling interoperability with other A2A-compatible agents.

- **Agent card**: `GET /a2a/app/.well-known/agent.json`
- **JSON-RPC endpoint**: `POST /a2a/app`

Test with the [A2A Inspector](https://github.com/a2aproject/a2a-inspector):
```bash
# Start the server, then open A2A Inspector and point it to:
http://localhost:8000/a2a/app
```

---

## Observability

MSACon exports telemetry via OpenTelemetry to Google Cloud:

| Signal | Destination | Enabled by default |
|--------|------------|-------------------|
| Distributed traces | Cloud Trace | ✅ Yes |
| Structured logs | Cloud Logging | ✅ Yes |
| GenAI prompt/response logs | GCS bucket | Requires `LOGS_BUCKET_NAME` |

To enable full prompt/response logging:
```env
LOGS_BUCKET_NAME=gs://your-logging-bucket
OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=NO_CONTENT
```

---

## License

This project was created for the MSACon competition submission. See [LICENSE](LICENSE) if applicable.
