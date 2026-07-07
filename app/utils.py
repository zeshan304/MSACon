import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import ks_2samp
import os

DATA_PATH = "f:/MSACon/msacon/data/concrete_data.xlsx"

INGREDIENTS = [
    'cement', 'blast_furnace_slag', 'fly_ash', 'water',
    'superplasticizer', 'coarse_aggregate', 'fine_aggregate', 'age'
]

# Simple costs per kg of components
INGREDIENT_COSTS = {
    'cement': 0.15,
    'blast_furnace_slag': 0.08,
    'fly_ash': 0.06,
    'water': 0.01,
    'superplasticizer': 1.20,
    'coarse_aggregate': 0.03,
    'fine_aggregate': 0.04,
    'age': 0.0
}

def load_data(drift_scenario: str = "normal"):
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    
    df = pd.read_excel(DATA_PATH)
    
    # Validate columns
    for col in INGREDIENTS + ['concrete_compressive_strength']:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
            
    # Simulate drift by modifying incoming data if requested
    if drift_scenario == "drifted":
        # Introduce significant shift in cement and age distributions (data drift)
        df['cement'] = df['cement'] * 1.45
        df['water'] = df['water'] * 0.85
        df['concrete_compressive_strength'] = df['concrete_compressive_strength'] * 1.3
        
    return df

def validate_and_scale(df: pd.DataFrame):
    # Scale variables using a simple z-score normalization manually to keep it transparent
    scaled_df = df.copy()
    stats = {}
    for col in INGREDIENTS:
        mean = df[col].mean()
        std = df[col].std()
        if std == 0:
            std = 1.0
        scaled_df[col] = (df[col] - mean) / std
        stats[col] = {'mean': mean, 'std': std}
    return scaled_df, stats

def train_and_evaluate(df: pd.DataFrame):
    X = df[INGREDIENTS]
    y = df['concrete_compressive_strength']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Baseline Model: Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_rmse = float(np.sqrt(mean_squared_error(y_test, lr_pred)))
    lr_r2 = float(r2_score(y_test, lr_pred))
    
    # Advanced Model: Random Forest
    rf = RandomForestRegressor(n_estimators=50, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_rmse = float(np.sqrt(mean_squared_error(y_test, rf_pred)))
    rf_r2 = float(r2_score(y_test, rf_pred))
    
    # Select best model
    if rf_r2 > lr_r2:
        return {
            'best_model_name': 'RandomForestRegressor',
            'best_model_rmse': rf_rmse,
            'best_model_r2': rf_r2,
            'model_object': rf
        }
    else:
        return {
            'best_model_name': 'LinearRegression',
            'best_model_rmse': lr_rmse,
            'best_model_r2': lr_r2,
            'model_object': lr
        }

def run_drift_detection(reference_df: pd.DataFrame, current_df: pd.DataFrame):
    # Run KS-test on 'cement' distribution to detect data drift
    ref_cement = reference_df['cement'].values
    cur_cement = current_df['cement'].values
    
    stat, p_val = ks_2samp(ref_cement, cur_cement)
    # If p-value is small, distributions differ significantly
    drift_detected = bool(p_val < 0.05)
    
    return {
        'drift_detected': drift_detected,
        'ks_statistic': float(stat),
        'p_value': float(p_val)
    }

def optimize_mix(best_model, target_strength: float, average_mix: pd.Series):
    # Simple search around the average mix to find a lower cost mix that meets or exceeds target strength
    best_cost = float('inf')
    best_mix = None
    
    # Define search space around average mix
    variations = []
    np.random.seed(42)
    
    for _ in range(500):
        candidate = average_mix.copy()
        # Perturb cement, slag, fly ash, water, superplasticizer
        candidate['cement'] = max(100.0, candidate['cement'] + np.random.normal(0, 30))
        candidate['blast_furnace_slag'] = max(0.0, candidate['blast_furnace_slag'] + np.random.normal(0, 20))
        candidate['fly_ash'] = max(0.0, candidate['fly_ash'] + np.random.normal(0, 15))
        candidate['superplasticizer'] = max(0.0, candidate['superplasticizer'] + np.random.normal(0, 2))
        
        # Adjust water to maintain consistency based on superplasticizer changes
        # (more superplasticizer means we can reduce water)
        candidate['water'] = max(120.0, candidate['water'] - 2.0 * candidate['superplasticizer'] + np.random.normal(0, 10))
        
        # Calculate cost
        cost = sum(candidate[ing] * INGREDIENT_COSTS[ing] for ing in INGREDIENTS if ing in INGREDIENT_COSTS)
        
        # Predict strength using the trained model
        input_data = pd.DataFrame([candidate[INGREDIENTS]])
        pred_strength = float(best_model.predict(input_data)[0])
        
        if pred_strength >= target_strength and cost < best_cost:
            best_cost = cost
            best_mix = candidate[INGREDIENTS].to_dict()
            
    if best_mix is None:
        # Fallback to current average
        best_mix = average_mix[INGREDIENTS].to_dict()
        best_cost = sum(best_mix[ing] * INGREDIENT_COSTS[ing] for ing in INGREDIENTS if ing in INGREDIENT_COSTS)
        
    return best_mix, best_cost
