from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List

class WorkflowInput(BaseModel):
    target_strength: float = Field(default=30.0, description="Target concrete compressive strength in MPa")
    drift_scenario: str = Field(default="normal", description="Drift scenario to simulate: 'normal' or 'drifted'")

class WorkflowState(BaseModel):
    retrain_count: int = Field(default=0, description="Number of retraining loops executed")
    drift_scenario: str = Field(default="normal")
    target_strength: float = Field(default=30.0)
    ml_rmse_threshold: float = Field(default=5.0)
    ml_r2_threshold: float = Field(default=0.7)
    data_validation_passed: bool = Field(default=False)
    raw_shape: List[int] = Field(default_factory=list)
    best_model_name: str = Field(default="")
    best_model_rmse: float = Field(default=0.0)
    best_model_r2: float = Field(default=0.0)
    deployed_endpoint: str = Field(default="")
    drift_detected: bool = Field(default=False)
    ks_statistic: float = Field(default=0.0)
    p_value: float = Field(default=1.0)
    business_summary: str = Field(default="")

class ScopingOutput(BaseModel):
    target_strength: float
    ml_rmse_threshold: float
    ml_r2_threshold: float

class DataEngineeringOutput(BaseModel):
    data_validation_passed: bool
    raw_shape: List[int]
    message: str

class ModelingOutput(BaseModel):
    best_model_name: str
    best_model_rmse: float
    best_model_r2: float

class DeploymentOutput(BaseModel):
    deployed_endpoint: str
    api_status: str

class MonitoringOutput(BaseModel):
    drift_detected: bool
    ks_statistic: float
    p_value: float
    message: str

class BusinessAnalysisOutput(BaseModel):
    cost_benefit_ratio: float
    optimal_mix: Dict[str, float]
    summary: str
