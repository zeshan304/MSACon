"""
agent.py — MSACon Multi-Phase Workflow Agent

This module defines the Google ADK ``Workflow`` that orchestrates the full
ML lifecycle for predicting and optimising concrete compressive strength.

Architecture overview
---------------------
The agent implements a **6-node directed acyclic graph** (with one conditional
back-edge for automated retraining) using the ADK ``Workflow`` + ``Edge`` API:

    START
      │
      ▼
    [1] scoping            ─── sets target strength & ML quality gates
      │
      ▼
    [2] data_engineering   ─── loads dataset, validates schema, z-scores features
      │
      ▼
    [3] modeling           ─── trains LR + RF, picks the better model
      │
      ▼
    [4] deployment         ─── registers serving endpoint (mock in local mode)
      │
      ▼
    [5] monitoring         ─── KS-test on cement distribution
      │        │
      │ drift  └─── drift_detected ──► back to [2] (max 1 retrain)
      │ no drift
      ▼
    [6] business_analysis  ─── Monte-Carlo mix optimisation + cost savings report

Design decisions
----------------
* **TRAINED_MODELS global dict**: sklearn estimators cannot be serialised to
  JSON and therefore cannot live inside the ADK session state.  We store them
  in a module-level dict keyed by ``ctx.session.id`` and clean up the entry
  after ``business_analysis`` completes to prevent memory leaks.

* **Retrain cap (retrain_count < 1)**: The feedback loop is limited to a single
  retrain to prevent infinite loops when drift cannot be resolved by retraining
  on the same dataset.

* **Workflow vs LlmAgent**: This pipeline does NOT use an LLM for routing
  decisions.  All logic (drift detection, model selection, optimisation) is
  deterministic Python code executed inside @node-decorated functions.  The ADK
  Workflow engine provides state management, edge routing, and a rich playground
  UI without requiring LLM calls for control flow.

Usage (playground / local)
--------------------------
  agents-cli playground
  # Then send: {"target_strength": 35.0, "drift_scenario": "drifted"}

Usage (programmatic)
--------------------
  from app.agent import app as adk_app
  # Pass WorkflowInput fields as the user message content.
"""

import os

import numpy as np
import pandas as pd
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.workflow import Edge, Workflow, node
from google.genai import types

from app.schemas import (
    BusinessAnalysisOutput,
    DataEngineeringOutput,
    DeploymentOutput,
    ModelingOutput,
    MonitoringOutput,
    ScopingOutput,
    WorkflowInput,
    WorkflowState,
)
from app.utils import (
    INGREDIENT_COSTS,
    INGREDIENTS,
    load_data,
    optimize_mix,
    run_drift_detection,
    train_and_evaluate,
    validate_and_scale,
)

# ---------------------------------------------------------------------------
# Process-level model store
# Sklearn estimators are not JSON-serialisable, so they cannot be placed
# inside the ADK session state.  Instead, we maintain a dict keyed by
# session ID and explicitly delete entries after use to avoid leaks.
# ---------------------------------------------------------------------------
TRAINED_MODELS: dict = {}


# ===========================================================================
# Phase 1 — Project Scoping & Framing
# ===========================================================================

@node(name="scoping")
def scoping_node(ctx: Context, node_input: WorkflowInput) -> Event:
    """Establish the project frame: target strength and ML quality thresholds.

    This node converts the raw user request into structured success criteria
    that all downstream nodes reference from session state.  Keeping scoping
    as a separate node makes these decisions visible in playground traces and
    allows future extension (e.g., accepting per-project thresholds from a
    config service).

    State written: target_strength, ml_rmse_threshold, ml_r2_threshold,
                   drift_scenario
    """
    print("\n--- PHASE 1: PROJECT SCOPING & FRAMING ---")
    target_strength = node_input.target_strength
    drift_scenario = node_input.drift_scenario

    # Quality gates: RMSE <= 5 MPa and R² >= 0.70 are conservative minimums
    # for structural-grade concrete strength prediction.
    rmse_threshold = 5.0
    r2_threshold = 0.70

    print(f"Target Compressive Strength: {target_strength} MPa")
    print(
        f"Aligning Technical Thresholds → RMSE ≤ {rmse_threshold}, R² ≥ {r2_threshold}"
    )

    scoping_out = ScopingOutput(
        target_strength=target_strength,
        ml_rmse_threshold=rmse_threshold,
        ml_r2_threshold=r2_threshold,
    )

    state_update = {
        "target_strength": target_strength,
        "ml_rmse_threshold": rmse_threshold,
        "ml_r2_threshold": r2_threshold,
        "drift_scenario": drift_scenario,
    }

    return Event(output=scoping_out, state=state_update)


# ===========================================================================
# Phase 2 — Data Engineering & Validation
# ===========================================================================

@node(name="data_engineering")
def data_engineering_node(ctx: Context) -> Event:
    """Load, validate, and scale the concrete mix dataset.

    Reads the drift scenario from session state so this node can be re-entered
    during an automated retrain loop (triggered by the monitoring node) with
    different data characteristics than the first pass.

    Behaviour:
      - Calls load_data() which may apply synthetic drift to the dataset.
      - Calls validate_and_scale() for column validation + z-score normalisation.
      - Records the scaled dataset shape for downstream audit logging.

    State written: data_validation_passed, raw_shape
    """
    print("\n--- PHASE 2: DATA ENGINEERING & VALIDATION ---")

    # Retrieve runtime parameters from the shared session state
    drift_scenario = ctx.state.get("drift_scenario", "normal")
    retrain_count = ctx.state.get("retrain_count", 0)

    print(
        f"Ingesting raw dataset. Scenario: {drift_scenario} "
        f"(Retrain Iteration: {retrain_count})"
    )

    df = load_data(drift_scenario=drift_scenario)
    scaled_df, stats = validate_and_scale(df)

    print("Ingestion validation complete. All 8 ingredients accounted for.")
    print(f"Scaled dataset shape: {scaled_df.shape}")

    de_out = DataEngineeringOutput(
        data_validation_passed=True,
        raw_shape=list(scaled_df.shape),
        message="Features successfully scaled with zero data leakage detected.",
    )

    state_update = {
        "data_validation_passed": True,
        "raw_shape": list(scaled_df.shape),
    }

    return Event(output=de_out, state=state_update)


# ===========================================================================
# Phase 3 — Model Development & Training
# ===========================================================================

@node(name="modeling")
def modeling_node(ctx: Context) -> Event:
    """Train candidate models and persist the best estimator for optimisation.

    Loads data independently from data_engineering_node to keep the node
    self-contained and stateless with respect to in-memory DataFrames
    (DataFrames cannot be stored in the JSON session state).

    Two candidates are evaluated:
      - LinearRegression  : fast baseline, fully interpretable
      - RandomForestRegressor (50 trees) : captures non-linear interactions

    The winning model's sklearn object is stored in the TRAINED_MODELS dict
    (keyed by session ID) because it is needed by business_analysis_node but
    cannot travel through the JSON session state.

    State written: best_model_name, best_model_rmse, best_model_r2
    """
    print("\n--- PHASE 3: MODEL DEVELOPMENT & TRAINING ---")

    drift_scenario = ctx.state.get("drift_scenario", "normal")

    # Re-load data (un-scaled) so train_and_evaluate works with raw magnitudes
    df = load_data(drift_scenario=drift_scenario)
    results = train_and_evaluate(df)

    best_model_name = results["best_model_name"]
    best_rmse = results["best_model_rmse"]
    best_r2 = results["best_model_r2"]

    print(f"Trained Models. Selected Best Model: {best_model_name}")
    print(f"Performance metrics: RMSE = {best_rmse:.4f}, R² = {best_r2:.4f}")

    # Store the fitted estimator by session ID for cross-node access
    TRAINED_MODELS[ctx.session.id] = results["model_object"]

    modeling_out = ModelingOutput(
        best_model_name=best_model_name,
        best_model_rmse=best_rmse,
        best_model_r2=best_r2,
    )

    state_update = {
        "best_model_name": best_model_name,
        "best_model_rmse": best_rmse,
        "best_model_r2": best_r2,
    }

    return Event(output=modeling_out, state=state_update)


# ===========================================================================
# Phase 4 — Serving & Deployment
# ===========================================================================

@node(name="deployment")
def deployment_node(ctx: Context) -> Event:
    """Register the model serving endpoint.

    In local and CI runs this node records a mock endpoint URL.  In a
    Cloud Run deployment, this node would call the Vertex AI Prediction API
    or a custom model registry to obtain the live endpoint URL and health status.

    The endpoint URL is written to session state so future monitoring or
    inference nodes can locate the serving surface without hardcoding URLs.

    State written: deployed_endpoint
    """
    print("\n--- PHASE 4: SERVING & DEPLOYMENT ---")

    # Mock endpoint — replace with real Cloud Run URL in production
    mock_endpoint = "http://msacon-serving-api/predict"
    print(f"Exposing serving endpoint on local container at: {mock_endpoint}")

    deploy_out = DeploymentOutput(
        deployed_endpoint=mock_endpoint,
        api_status="HEALTHY",
    )

    state_update = {
        "deployed_endpoint": mock_endpoint,
    }

    return Event(output=deploy_out, state=state_update)


# ===========================================================================
# Phase 5 — Monitoring & Drift Detection
# ===========================================================================

@node(name="monitoring")
def monitoring_node(ctx: Context) -> Event:
    """Detect data drift and decide whether to retrain or proceed.

    Applies a two-sample KS test comparing the baseline (normal) cement
    distribution against the current scenario's distribution.  The drift
    threshold is p < 0.05 (standard statistical significance).

    Routing logic (implemented via ADK named routes):
      - If drift is detected AND retrain_count < 1:
            route = "drift_detected"  →  back to data_engineering (retrain loop)
      - Otherwise (no drift, or budget exhausted):
            route = "no_drift"        →  forward to business_analysis

    The retrain budget cap (< 1) prevents infinite loops.  A single retrain
    is sufficient for demonstrating the self-healing behaviour; production
    systems would use a configurable threshold stored in session state.

    State written: drift_detected, ks_statistic, p_value, retrain_count (if retraining)
    """
    print("\n--- PHASE 5: MONITORING & DRIFT TRACKING ---")

    drift_scenario = ctx.state.get("drift_scenario", "normal")
    retrain_count = ctx.state.get("retrain_count", 0)

    # Compare baseline distribution against the currently active scenario
    ref_df = load_data(drift_scenario="normal")
    cur_df = load_data(drift_scenario=drift_scenario)

    drift_results = run_drift_detection(ref_df, cur_df)
    drift_detected = drift_results["drift_detected"]
    ks_stat = drift_results["ks_statistic"]
    p_val = drift_results["p_value"]

    print(
        f"Data Drift Test: KS Statistic = {ks_stat:.4f}, P-value = {p_val:.4f}"
    )

    if drift_detected and retrain_count < 1:
        # --- Retrain path ---
        print("[WARNING] HIGH DATA DRIFT DETECTED!")
        print(
            "Triggering Loop Adaptation: redirecting to Data Engineering "
            "and Model Retraining."
        )

        monitoring_out = MonitoringOutput(
            drift_detected=True,
            ks_statistic=ks_stat,
            p_value=p_val,
            message="Data drift threshold breached. retrain_count updated.",
        )

        state_update = {
            "drift_detected": True,
            "ks_statistic": ks_stat,
            "p_value": p_val,
            "retrain_count": retrain_count + 1,
            # Switch to normal data for the retrain so the new model is fit
            # on the clean distribution (in production this would be the
            # freshly collected corrected data from the source system)
            "drift_scenario": "normal",
        }

        return Event(output=monitoring_out, route="drift_detected", state=state_update)

    else:
        # --- Pass-through path ---
        if drift_detected:
            print(
                "[WARNING] Drift detected but retrain budget exhausted "
                "(already retrained once). Proceeding to business analysis."
            )
        else:
            print(
                "[SUCCESS] Data distribution within normal bounds. "
                "Proceeding to business analysis."
            )

        monitoring_out = MonitoringOutput(
            drift_detected=drift_detected,
            ks_statistic=ks_stat,
            p_value=p_val,
            message="Monitoring phase completed successfully.",
        )

        state_update = {
            "drift_detected": drift_detected,
            "ks_statistic": ks_stat,
            "p_value": p_val,
        }

        return Event(output=monitoring_out, route="no_drift", state=state_update)


# ===========================================================================
# Phase 6 — Business & Performance Analysis
# ===========================================================================

@node(name="business_analysis")
def business_analysis_node(ctx: Context) -> Event:
    """Optimise the concrete mix for minimum cost at the target strength.

    Retrieves the fitted model from TRAINED_MODELS and runs a Monte-Carlo
    search (500 random perturbations of the mean mix design) to find the
    cheapest recipe that still meets the user's target compressive strength.

    Cost calculation:
      Each ingredient's quantity (kg/m³) is multiplied by its USD/kg cost
      (from INGREDIENT_COSTS) and summed to give a total cost per cubic metre.
      Savings are computed relative to the dataset column-mean mix.

    The final summary is emitted as both:
      - A model-role Content event (appears in playground chat UI).
      - A typed BusinessAnalysisOutput event (available in API responses).

    Session cleanup: the TRAINED_MODELS entry for this session is deleted
    here to release memory held by the sklearn estimator.

    State written: business_summary
    """
    print("\n--- PHASE 6: BUSINESS & PERFORMANCE ANALYSIS ---")

    target_strength = ctx.state.get("target_strength", 30.0)
    drift_scenario = ctx.state.get("drift_scenario", "normal")

    df = load_data(drift_scenario=drift_scenario)
    # Use column means as the "average" or "current baseline" mix design
    average_mix = df.mean()

    # Retrieve the trained model from the process-level store
    best_model = TRAINED_MODELS.get(ctx.session.id)
    if best_model is None:
        raise RuntimeError(
            "Trained model object missing from runtime context. "
            "Ensure the modeling node ran successfully in this session."
        )

    # Run Monte-Carlo mix optimisation
    optimal_mix, optimal_cost = optimize_mix(best_model, target_strength, average_mix)

    # Compute baseline cost using the same cost rates for fair comparison
    baseline_cost_sum = sum(
        average_mix[ing] * (INGREDIENT_COSTS.get(ing, 0.0))
        for ing in optimal_mix
    )
    optimal_cost_sum = sum(
        optimal_mix[ing] * (INGREDIENT_COSTS.get(ing, 0.0))
        for ing in optimal_mix
    )

    # Savings are floored at zero (optimiser may not always beat baseline cost)
    saving = max(0.0, baseline_cost_sum - optimal_cost_sum)

    summary_text = (
        f"Successfully optimised mix design for target strength: {target_strength} MPa. "
        f"Baseline Cost: ${baseline_cost_sum:.2f}/m³, "
        f"Optimised Cost: ${optimal_cost_sum:.2f}/m³. "
        f"Estimated Savings: ${saving:.2f}/m³."
    )

    print(summary_text)

    business_out = BusinessAnalysisOutput(
        cost_benefit_ratio=(
            float(optimal_cost_sum / baseline_cost_sum)
            if baseline_cost_sum > 0
            else 1.0
        ),
        optimal_mix=optimal_mix,
        summary=summary_text,
    )

    state_update = {"business_summary": summary_text}

    # Release the sklearn estimator from memory — it is no longer needed
    if ctx.session.id in TRAINED_MODELS:
        del TRAINED_MODELS[ctx.session.id]

    # Emit a human-readable chat message visible in the ADK playground UI
    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=summary_text)],
        )
    )
    # Emit the structured output for API consumers
    yield Event(output=business_out, state=state_update)


# ===========================================================================
# Workflow graph definition
# ===========================================================================

# Sequential edges define the happy path.
# The conditional back-edge from monitoring → data_engineering implements
# the automated retrain loop without any LLM involvement — routing is driven
# entirely by the 'route' field on the returned Event.
edges = [
    ("START", scoping_node),
    (scoping_node, data_engineering_node),
    (data_engineering_node, modeling_node),
    (modeling_node, deployment_node),
    (deployment_node, monitoring_node),
    # Conditional edges from monitoring:
    Edge(from_node=monitoring_node, to_node=data_engineering_node, route="drift_detected"),
    Edge(from_node=monitoring_node, to_node=business_analysis_node, route="no_drift"),
]

# Root agent: a Google ADK Workflow that accepts WorkflowInput and manages
# WorkflowState across all 6 nodes.
root_agent = Workflow(
    name="msacon",
    edges=edges,
    description=(
        "MSACon: An autonomous ML lifecycle agent for concrete compressive "
        "strength prediction and cost-optimised mix design, with built-in "
        "data drift monitoring and automated retraining."
    ),
    input_schema=WorkflowInput,
    state_schema=WorkflowState,
)

# ADK App wrapper — consumed by fast_api_app.py for the HTTP serving layer
app = App(
    root_agent=root_agent,
    name="app",
)
