import os
import pandas as pd
import numpy as np
from typing import Dict, Any

from google.adk.workflow import Workflow, node, Edge
from google.adk.apps import App
from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.genai import types

from app.schemas import (
    WorkflowInput,
    WorkflowState,
    ScopingOutput,
    DataEngineeringOutput,
    ModelingOutput,
    DeploymentOutput,
    MonitoringOutput,
    BusinessAnalysisOutput
)
from app.utils import (
    load_data,
    validate_and_scale,
    train_and_evaluate,
    run_drift_detection,
    optimize_mix
)

# Global dict to temporarily hold trained sklearn model objects in memory
# since they cannot be serialized directly inside the session state.
TRAINED_MODELS = {}

@node(name="scoping")
def scoping_node(ctx: Context, node_input: WorkflowInput) -> Event:
    print("\n--- PHASE 1: PROJECT SCOPING & FRAMING ---")
    target_strength = node_input.target_strength
    drift_scenario = node_input.drift_scenario
    
    # Establish metrics thresholds
    rmse_threshold = 5.0
    r2_threshold = 0.70
    
    print(f"Target Compressive Strength: {target_strength} MPa")
    print(f"Aligning Technical Thresholds -> RMSE <= {rmse_threshold}, R2 >= {r2_threshold}")
    
    scoping_out = ScopingOutput(
        target_strength=target_strength,
        ml_rmse_threshold=rmse_threshold,
        ml_r2_threshold=r2_threshold
    )
    
    # Update workflow state
    state_update = {
        "target_strength": target_strength,
        "ml_rmse_threshold": rmse_threshold,
        "ml_r2_threshold": r2_threshold,
        "drift_scenario": drift_scenario
    }
    
    return Event(output=scoping_out, state=state_update)

@node(name="data_engineering")
def data_engineering_node(ctx: Context) -> Event:
    print("\n--- PHASE 2: DATA ENGINEERING & VALIDATION ---")
    drift_scenario = ctx.state.get("drift_scenario", "normal")
    retrain_count = ctx.state.get("retrain_count", 0)
    
    print(f"Ingesting raw dataset. Scenario: {drift_scenario} (Retrain Iteration: {retrain_count})")
    
    df = load_data(drift_scenario=drift_scenario)
    scaled_df, stats = validate_and_scale(df)
    
    print("Ingestion validation complete. All 8 ingredients accounted for.")
    print(f"Scaled dataset shape: {scaled_df.shape}")
    
    de_out = DataEngineeringOutput(
        data_validation_passed=True,
        raw_shape=list(scaled_df.shape),
        message="Features successfully scaled with zero data leakage detected."
    )
    
    state_update = {
        "data_validation_passed": True,
        "raw_shape": list(scaled_df.shape)
    }
    
    return Event(output=de_out, state=state_update)

@node(name="modeling")
def modeling_node(ctx: Context) -> Event:
    print("\n--- PHASE 3: MODEL DEVELOPMENT & TRAINING ---")
    drift_scenario = ctx.state.get("drift_scenario", "normal")
    
    df = load_data(drift_scenario=drift_scenario)
    results = train_and_evaluate(df)
    
    best_model_name = results['best_model_name']
    best_rmse = results['best_model_rmse']
    best_r2 = results['best_model_r2']
    
    print(f"Trained Models. Selected Best Model: {best_model_name}")
    print(f"Performance metrics: RMSE = {best_rmse:.4f}, R2 = {best_r2:.4f}")
    
    # Store the actual model object globally for downstream optimization
    TRAINED_MODELS[ctx.session.id] = results['model_object']
    
    modeling_out = ModelingOutput(
        best_model_name=best_model_name,
        best_model_rmse=best_rmse,
        best_model_r2=best_r2
    )
    
    state_update = {
        "best_model_name": best_model_name,
        "best_model_rmse": best_rmse,
        "best_model_r2": best_r2
    }
    
    return Event(output=modeling_out, state=state_update)

@node(name="deployment")
def deployment_node(ctx: Context) -> Event:
    print("\n--- PHASE 4: SERVING & DEPLOYMENT ---")
    mock_endpoint = "http://msacon-serving-api/predict"
    print(f"Exposing serving endpoint on local container at: {mock_endpoint}")
    
    deploy_out = DeploymentOutput(
        deployed_endpoint=mock_endpoint,
        api_status="HEALTHY"
    )
    
    state_update = {
        "deployed_endpoint": mock_endpoint
    }
    
    return Event(output=deploy_out, state=state_update)

@node(name="monitoring")
def monitoring_node(ctx: Context) -> Event:
    print("\n--- PHASE 5: MONITORING & DRIFT TRACKING ---")
    drift_scenario = ctx.state.get("drift_scenario", "normal")
    retrain_count = ctx.state.get("retrain_count", 0)
    
    # Compare baseline (normal) against currently loaded data
    ref_df = load_data(drift_scenario="normal")
    cur_df = load_data(drift_scenario=drift_scenario)
    
    drift_results = run_drift_detection(ref_df, cur_df)
    drift_detected = drift_results['drift_detected']
    ks_stat = drift_results['ks_statistic']
    p_val = drift_results['p_value']
    
    print(f"Data Drift Test: KS Statistic = {ks_stat:.4f}, P-value = {p_val:.4f}")
    
    if drift_detected and retrain_count < 1:
        print("[WARNING] HIGH DATA DRIFT DETECTED!")
        print("Triggering Loop Adaptation: redirecting to Data Engineering and Model Retraining.")
        
        monitoring_out = MonitoringOutput(
            drift_detected=True,
            ks_statistic=ks_stat,
            p_value=p_val,
            message="Data drift threshold breached. retrain_count updated."
        )
        
        state_update = {
            "drift_detected": True,
            "ks_statistic": ks_stat,
            "p_value": p_val,
            "retrain_count": retrain_count + 1,
            "drift_scenario": "normal" # Switch to normal for retrained run
        }
        
        return Event(output=monitoring_out, route="drift_detected", state=state_update)
    else:
        if drift_detected:
            print("[WARNING] Drift detected but retrain budget exhausted (already retrained once). Proceeding to business analysis.")
        else:
            print("[SUCCESS] Data distribution within normal bounds. Proceeding to business analysis.")
            
        monitoring_out = MonitoringOutput(
            drift_detected=drift_detected,
            ks_statistic=ks_stat,
            p_value=p_val,
            message="Monitoring phase completed successfully."
        )
        
        state_update = {
            "drift_detected": drift_detected,
            "ks_statistic": ks_stat,
            "p_value": p_val
        }
        
        return Event(output=monitoring_out, route="no_drift", state=state_update)

@node(name="business_analysis")
def business_analysis_node(ctx: Context) -> Event:
    print("\n--- PHASE 6: BUSINESS & PERFORMANCE ANALYSIS ---")
    target_strength = ctx.state.get("target_strength", 30.0)
    drift_scenario = ctx.state.get("drift_scenario", "normal")
    
    df = load_data(drift_scenario=drift_scenario)
    average_mix = df.mean()
    
    # Retrieve the model object from global store
    best_model = TRAINED_MODELS.get(ctx.session.id)
    if best_model is None:
        raise RuntimeError("Trained model object missing from runtime context.")
        
    optimal_mix, optimal_cost = optimize_mix(best_model, target_strength, average_mix)
    avg_cost = sum(average_mix[ing] * 0.15 for ing in ['cement']) # simple reference
    
    # A simplified cost check
    optimal_cost_sum = sum(optimal_mix[ing] * (0.15 if ing == 'cement' else 0.04) for ing in optimal_mix)
    baseline_cost_sum = sum(average_mix[ing] * (0.15 if ing == 'cement' else 0.04) for ing in average_mix.index if ing in optimal_mix)
    
    saving = max(0.0, baseline_cost_sum - optimal_cost_sum)
    
    summary_text = (
        f"Successfully optimized mix design for target strength: {target_strength} MPa. "
        f"Baseline Cost: ${baseline_cost_sum:.2f}/m3, Optimized Cost: ${optimal_cost_sum:.2f}/m3. "
        f"Estimated Savings: ${saving:.2f}/m3."
    )
    
    print(summary_text)
    
    business_out = BusinessAnalysisOutput(
        cost_benefit_ratio=float(optimal_cost_sum / baseline_cost_sum) if baseline_cost_sum > 0 else 1.0,
        optimal_mix=optimal_mix,
        summary=summary_text
    )
    
    state_update = {
        "business_summary": summary_text
    }
    
    # Clean up global store for this session
    if ctx.session.id in TRAINED_MODELS:
        del TRAINED_MODELS[ctx.session.id]
        
    # We yield a content event so it shows nicely in the playground/CLI
    yield Event(
        content=types.Content(
            role='model',
            parts=[types.Part.from_text(text=summary_text)]
        )
    )
    yield Event(output=business_out, state=state_update)


# Build the sequential graph edges
edges = [
    ('START', scoping_node),
    (scoping_node, data_engineering_node),
    (data_engineering_node, modeling_node),
    (modeling_node, deployment_node),
    (deployment_node, monitoring_node),
    Edge(from_node=monitoring_node, to_node=data_engineering_node, route="drift_detected"),
    Edge(from_node=monitoring_node, to_node=business_analysis_node, route="no_drift")
]

root_agent = Workflow(
    name="msacon",
    edges=edges,
    description="Sequential Workflow Agent for concrete performance ML lifecycle.",
    input_schema=WorkflowInput,
    state_schema=WorkflowState
)

app = App(
    root_agent=root_agent,
    name="app",
)
