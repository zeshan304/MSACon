"""
schemas.py — Pydantic models for MSACon workflow inputs, state, and outputs.

Each workflow node in the Google ADK Workflow engine exchanges typed data through
Pydantic models rather than raw dicts.  This provides:
  - Automatic validation at node boundaries (type errors surface early).
  - Self-documenting field semantics via Field(description=...).
  - Clean serialisation into the ADK session state (JSON-compatible).

Structure
---------
WorkflowInput   — user-facing parameters supplied when the workflow is triggered.
WorkflowState   — mutable session state propagated across all nodes.
ScopingOutput   — output schema for the scoping node (Phase 1).
DataEngineeringOutput — output for the data-engineering node (Phase 2).
ModelingOutput  — output for the modeling node (Phase 3).
DeploymentOutput — output for the deployment node (Phase 4).
MonitoringOutput — output for the monitoring node (Phase 5).
BusinessAnalysisOutput — output for the business-analysis node (Phase 6).
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Workflow entry point
# ---------------------------------------------------------------------------

class WorkflowInput(BaseModel):
    """Parameters supplied by the user when triggering the MSACon pipeline.

    These values drive the scoping phase and propagate through session state
    to influence downstream nodes (data loading, monitoring, optimisation).
    """

    target_strength: float = Field(
        default=30.0,
        description=(
            "Target compressive strength in MPa that the optimised concrete mix "
            "must achieve.  Typical structural concrete ranges from 20–60 MPa."
        ),
    )
    drift_scenario: str = Field(
        default="normal",
        description=(
            "Data drift scenario for the monitoring demo. "
            "  'normal'  — use the dataset as-is (no artificial drift). "
            "  'drifted' — synthetically shift cement/water distributions to "
            "              trigger the automated retrain feedback loop."
        ),
    )


# ---------------------------------------------------------------------------
# Mutable session state — shared across all nodes via ctx.state
# ---------------------------------------------------------------------------

class WorkflowState(BaseModel):
    """Persistent state record passed through the ADK session between nodes.

    The ADK Workflow engine serialises this to JSON in the session store after
    each node completes, so all fields must be JSON-serialisable primitives.
    """

    # --- Tracking ---
    retrain_count: int = Field(
        default=0,
        description="Number of automated retrain loops executed this session (capped at 1).",
    )
    drift_scenario: str = Field(
        default="normal",
        description="Current drift scenario; updated to 'normal' after a retrain loop.",
    )

    # --- Scoping outputs ---
    target_strength: float = Field(default=30.0, description="User-requested target (MPa).")
    ml_rmse_threshold: float = Field(
        default=5.0,
        description="Maximum acceptable RMSE (MPa) for the selected model.",
    )
    ml_r2_threshold: float = Field(
        default=0.7,
        description="Minimum acceptable R² coefficient for the selected model.",
    )

    # --- Data engineering outputs ---
    data_validation_passed: bool = Field(
        default=False, description="True once column validation passes."
    )
    raw_shape: List[int] = Field(
        default_factory=list,
        description="Shape [rows, cols] of the loaded dataset.",
    )

    # --- Modeling outputs ---
    best_model_name: str = Field(default="", description="Class name of the winning model.")
    best_model_rmse: float = Field(default=0.0, description="Test-set RMSE of the best model.")
    best_model_r2: float = Field(default=0.0, description="Test-set R² of the best model.")

    # --- Deployment outputs ---
    deployed_endpoint: str = Field(
        default="", description="URL of the serving endpoint (mocked in local runs)."
    )

    # --- Monitoring outputs ---
    drift_detected: bool = Field(
        default=False, description="True if the KS-test p-value < 0.05."
    )
    ks_statistic: float = Field(
        default=0.0, description="KS test statistic from drift detection."
    )
    p_value: float = Field(
        default=1.0, description="KS test p-value; lower → stronger evidence of drift."
    )

    # --- Business analysis outputs ---
    business_summary: str = Field(
        default="", description="Human-readable cost-optimisation summary text."
    )


# ---------------------------------------------------------------------------
# Per-node output schemas
# ---------------------------------------------------------------------------

class ScopingOutput(BaseModel):
    """Output produced by the scoping node (Phase 1).

    Captures the project framing decisions: what strength we aim for and
    what quality gates the model must pass to be considered production-ready.
    """

    target_strength: float = Field(description="Confirmed target strength in MPa.")
    ml_rmse_threshold: float = Field(description="Agreed RMSE ceiling (MPa).")
    ml_r2_threshold: float = Field(description="Agreed minimum R² score.")


class DataEngineeringOutput(BaseModel):
    """Output produced by the data-engineering node (Phase 2).

    Confirms that the ingested dataset passed schema validation and records
    its dimensions for downstream logging and debugging.
    """

    data_validation_passed: bool = Field(
        description="Whether all required columns were found and validated."
    )
    raw_shape: List[int] = Field(description="[rows, columns] of the loaded dataset.")
    message: str = Field(description="Human-readable summary of the data-engineering step.")


class ModelingOutput(BaseModel):
    """Output produced by the modeling node (Phase 3).

    Records which model won the candidate comparison and its test-set metrics.
    The actual sklearn model object is stored separately in TRAINED_MODELS
    (a process-level dict) because sklearn estimators are not JSON-serialisable.
    """

    best_model_name: str = Field(description="sklearn class name of the selected model.")
    best_model_rmse: float = Field(description="Root-mean-square error on the test set (MPa).")
    best_model_r2: float = Field(description="R² coefficient of determination on the test set.")


class DeploymentOutput(BaseModel):
    """Output produced by the deployment node (Phase 4).

    In a local/demo run, the endpoint is a mock URL.  In a real deployment
    (Cloud Run, Vertex AI), this would be the live HTTPS endpoint.
    """

    deployed_endpoint: str = Field(description="URL of the serving endpoint.")
    api_status: str = Field(
        description="Health status of the deployed API (e.g. 'HEALTHY', 'DEGRADED')."
    )


class MonitoringOutput(BaseModel):
    """Output produced by the monitoring node (Phase 5).

    Contains the drift detection result.  When ``drift_detected`` is True and
    the retrain budget allows, the node routes back to data_engineering via the
    'drift_detected' edge — implementing the self-healing feedback loop.
    """

    drift_detected: bool = Field(description="True if KS-test indicates significant drift.")
    ks_statistic: float = Field(description="KS test statistic (0 = identical, 1 = fully separated).")
    p_value: float = Field(description="Statistical significance of the drift result.")
    message: str = Field(description="Explanation of the monitoring decision taken.")


class BusinessAnalysisOutput(BaseModel):
    """Output produced by the business-analysis node (Phase 6).

    The final deliverable: an optimised concrete mix that meets the target
    strength at lower material cost than the dataset average.
    """

    cost_benefit_ratio: float = Field(
        description=(
            "Ratio of optimised cost to baseline cost. "
            "Values < 1.0 indicate cost savings (e.g. 0.85 = 15% cheaper)."
        )
    )
    optimal_mix: Dict[str, float] = Field(
        description="Ingredient quantities (kg/m³) for the cost-optimised mix."
    )
    summary: str = Field(
        description="Human-readable narrative of the cost optimisation outcome."
    )
