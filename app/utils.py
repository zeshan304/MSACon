"""
utils.py — Core utility functions for the MSACon ML pipeline.

This module provides the statistical and machine-learning building blocks used
by every workflow node:

  - load_data()            : Reads the concrete dataset from Excel; optionally
                             simulates a data-drift scenario for monitoring demos.
  - validate_and_scale()   : Z-score normalizes all feature columns so models
                             receive comparable input magnitudes (zero data leakage
                             because stats are computed on the incoming batch, not
                             a pre-fitted scaler stored globally).
  - train_and_evaluate()   : Trains two candidate regressors (LinearRegression and
                             RandomForestRegressor) and returns the better performer
                             together with its sklearn model object for later use.
  - run_drift_detection()  : Applies the Kolmogorov–Smirnov two-sample test on the
                             cement feature, chosen as the primary strength driver,
                             to detect statistically significant distribution shifts.
  - optimize_mix()         : Monte-Carlo search across 500 random mix perturbations
                             to find the lowest-cost recipe that still meets the
                             user-specified target compressive strength.

Design notes
------------
* DATA_PATH is resolved at module load time relative to this file's location so
  the agent runs correctly regardless of the working directory the server starts
  from (fixes the previous hardcoded absolute path).
* INGREDIENT_COSTS are approximate USD/kg values used for cost-benefit analysis;
  they are intentionally centralised here so they can be updated without touching
  agent logic.
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Path resolution — locate the dataset relative to this source file so the
# agent works from any working directory (local dev, Docker, Cloud Run, etc.)
# ---------------------------------------------------------------------------
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_MODULE_DIR)
DATA_PATH = os.path.join(_PROJECT_ROOT, "data", "concrete_data.xlsx")

# ---------------------------------------------------------------------------
# Feature definitions
# The concrete dataset contains 8 mix-design inputs and 1 target variable.
# Reference: I-Cheng Yeh, "Modeling of strength of high performance concrete
# using artificial neural networks," Cement and Concrete Research, 1998.
# ---------------------------------------------------------------------------
INGREDIENTS = [
    "cement",           # kg/m³ — primary binding agent, highest cost driver
    "blast_furnace_slag",  # kg/m³ — supplementary cementitious material
    "fly_ash",          # kg/m³ — pozzolanic additive, reduces cost & heat
    "water",            # kg/m³ — w/c ratio strongly influences strength
    "superplasticizer", # kg/m³ — chemical admixture to improve workability
    "coarse_aggregate", # kg/m³ — gravel/crushed stone structural filler
    "fine_aggregate",   # kg/m³ — sand, fills voids between coarse particles
    "age",              # days — curing age; strength increases with time
]

# Approximate material costs in USD per kg (used for business-case analysis).
# Superplasticizer is notably expensive relative to weight.
INGREDIENT_COSTS = {
    "cement": 0.15,
    "blast_furnace_slag": 0.08,
    "fly_ash": 0.06,
    "water": 0.01,
    "superplasticizer": 1.20,
    "coarse_aggregate": 0.03,
    "fine_aggregate": 0.04,
    "age": 0.00,  # Age is not a purchasable material; cost is zero
}


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_data(drift_scenario: str = "normal") -> pd.DataFrame:
    """Load the concrete compressive-strength dataset from Excel.

    Args:
        drift_scenario: One of ``"normal"`` or ``"drifted"``.
            When ``"drifted"``, the function synthetically shifts the cement
            and water distributions to simulate production data drift.  This
            is used by the monitoring node to exercise the automated retrain
            feedback loop without requiring a separate dataset.

    Returns:
        A pandas DataFrame with columns for all 8 ingredients and the target
        ``concrete_compressive_strength`` (MPa).

    Raises:
        FileNotFoundError: If the Excel file cannot be found at DATA_PATH.
        ValueError: If any required column is missing from the spreadsheet.
    """
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Concrete dataset not found at '{DATA_PATH}'. "
            "Ensure data/concrete_data.xlsx is present in the project root."
        )

    df = pd.read_excel(DATA_PATH)

    # Guard: verify all required columns exist before any processing
    required_cols = INGREDIENTS + ["concrete_compressive_strength"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(
                f"Required column '{col}' missing from dataset. "
                f"Available columns: {list(df.columns)}"
            )

    # --- Drift simulation ---
    # Simulate a real-world scenario where incoming production data drifts
    # from the training distribution.  A 45% cement uplift and 15% water
    # reduction are large enough to trigger the KS-test in the monitoring node.
    if drift_scenario == "drifted":
        df["cement"] = df["cement"] * 1.45          # cement supply change
        df["water"] = df["water"] * 0.85             # water-cement ratio shift
        df["concrete_compressive_strength"] = (
            df["concrete_compressive_strength"] * 1.3
        )  # resulting strength change

    return df


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------

def validate_and_scale(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Z-score normalise all ingredient feature columns.

    Computes per-column mean and standard deviation from the provided
    DataFrame (NOT from a globally stored scaler), guaranteeing that no
    information from a future test set leaks into the scaling statistics.

    Args:
        df: Raw DataFrame as returned by ``load_data()``.

    Returns:
        A tuple of:
          - ``scaled_df``: Copy of *df* with ingredient columns normalised.
          - ``stats``: Dict mapping each column name to its ``{"mean", "std"}``.
    """
    scaled_df = df.copy()
    stats: dict = {}

    for col in INGREDIENTS:
        mean = df[col].mean()
        std = df[col].std()

        # Protect against zero-variance columns (e.g. constant age in subsets)
        if std == 0:
            std = 1.0

        scaled_df[col] = (df[col] - mean) / std
        stats[col] = {"mean": mean, "std": std}

    return scaled_df, stats


# ---------------------------------------------------------------------------
# Model Training & Evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate(df: pd.DataFrame) -> dict:
    """Train two candidate regressors and select the best by R² score.

    Candidate models:
      1. **LinearRegression** — fast baseline; interpretable coefficients.
      2. **RandomForestRegressor** — ensemble tree method; captures non-linear
         interactions between water-cement ratio, age, and admixtures.

    The 80/20 train-test split uses a fixed ``random_state`` so results are
    reproducible across workflow reruns.

    Args:
        df: Raw (un-scaled) concrete DataFrame.  Features are re-read from
            the INGREDIENTS list so scaling inside the model is optional.

    Returns:
        A dict with keys:
          - ``best_model_name``  : Human-readable model class name.
          - ``best_model_rmse``  : RMSE on the held-out test set (MPa).
          - ``best_model_r2``    : R² coefficient of determination on test set.
          - ``model_object``     : The fitted sklearn estimator (used downstream
                                   for mix optimisation).
    """
    X = df[INGREDIENTS]
    y = df["concrete_compressive_strength"]

    # Stratified split is not applicable to regression; fixed seed ensures
    # reproducibility across workflow retrain loops.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Baseline: Linear Regression ---
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_rmse = float(np.sqrt(mean_squared_error(y_test, lr_pred)))
    lr_r2 = float(r2_score(y_test, lr_pred))

    # --- Advanced: Random Forest ---
    # n_estimators=50 balances training speed with ensemble variance reduction.
    # For production, consider tuning via cross-validation.
    rf = RandomForestRegressor(n_estimators=50, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_rmse = float(np.sqrt(mean_squared_error(y_test, rf_pred)))
    rf_r2 = float(r2_score(y_test, rf_pred))

    # Select the model with higher R²; in ties, prefer the simpler model (LR)
    if rf_r2 > lr_r2:
        return {
            "best_model_name": "RandomForestRegressor",
            "best_model_rmse": rf_rmse,
            "best_model_r2": rf_r2,
            "model_object": rf,
        }
    else:
        return {
            "best_model_name": "LinearRegression",
            "best_model_rmse": lr_rmse,
            "best_model_r2": lr_r2,
            "model_object": lr,
        }


# ---------------------------------------------------------------------------
# Data Drift Detection
# ---------------------------------------------------------------------------

def run_drift_detection(
    reference_df: pd.DataFrame, current_df: pd.DataFrame
) -> dict:
    """Detect data drift via a two-sample Kolmogorov–Smirnov test.

    The KS test is applied to the **cement** column because cement content is
    the most influential feature for compressive strength (highest linear
    correlation in the dataset) and is the first indicator of supply-chain or
    formulation changes in real production environments.

    Significance threshold: p-value < 0.05 (i.e., 95% confidence that the
    two samples are drawn from different distributions).

    Args:
        reference_df: Baseline dataset (typically ``drift_scenario="normal"``).
        current_df:   Incoming production / post-deployment dataset.

    Returns:
        Dict with:
          - ``drift_detected`` : bool — True if p_value < 0.05.
          - ``ks_statistic``   : float — KS test statistic (0 to 1).
          - ``p_value``        : float — probability of observing this statistic
                                 under the null hypothesis of equal distributions.
    """
    ref_cement = reference_df["cement"].values
    cur_cement = current_df["cement"].values

    stat, p_val = ks_2samp(ref_cement, cur_cement)

    # Drift is declared significant at the conventional α = 0.05 level
    drift_detected = bool(p_val < 0.05)

    return {
        "drift_detected": drift_detected,
        "ks_statistic": float(stat),
        "p_value": float(p_val),
    }


# ---------------------------------------------------------------------------
# Mix Optimisation
# ---------------------------------------------------------------------------

def optimize_mix(
    best_model, target_strength: float, average_mix: pd.Series
) -> tuple[dict, float]:
    """Monte-Carlo search for the lowest-cost mix meeting a strength target.

    Algorithm:
      1. Start from the dataset's column-wise mean (``average_mix``).
      2. Generate 500 random perturbations of the key mix parameters.
      3. For each candidate, predict compressive strength with the trained model.
      4. Keep the candidate with the lowest material cost that still meets or
         exceeds ``target_strength`` (MPa).

    The water–superplasticizer coupling rule (adding SP reduces required water)
    mimics established concrete technology practice and prevents the optimiser
    from finding mixes with physically unreasonable water-cement ratios.

    Args:
        best_model:      A fitted sklearn regressor exposing ``.predict()``.
        target_strength: Minimum acceptable compressive strength in MPa.
        average_mix:     pandas Series of mean ingredient quantities (kg/m³)
                         as computed from the training dataset.

    Returns:
        Tuple of:
          - ``optimal_mix``  : Dict[ingredient → quantity (kg/m³)].
          - ``optimal_cost`` : Total material cost in USD/m³.
    """
    best_cost = float("inf")
    best_mix: dict | None = None

    # Fix the random seed so the optimisation is reproducible across runs
    np.random.seed(42)

    for _ in range(500):
        candidate = average_mix.copy()

        # Perturb mix components with Gaussian noise around the dataset mean.
        # Standard deviations are set to ~10-20% of typical ingredient ranges.
        candidate["cement"] = max(
            100.0, candidate["cement"] + np.random.normal(0, 30)
        )
        candidate["blast_furnace_slag"] = max(
            0.0, candidate["blast_furnace_slag"] + np.random.normal(0, 20)
        )
        candidate["fly_ash"] = max(
            0.0, candidate["fly_ash"] + np.random.normal(0, 15)
        )
        candidate["superplasticizer"] = max(
            0.0, candidate["superplasticizer"] + np.random.normal(0, 2)
        )

        # Water-SP coupling: each additional kg/m³ of superplasticizer allows
        # a ~2 kg/m³ water reduction while maintaining equivalent workability.
        candidate["water"] = max(
            120.0,
            candidate["water"]
            - 2.0 * candidate["superplasticizer"]
            + np.random.normal(0, 10),
        )

        # Compute total material cost for this candidate mix (USD/m³)
        cost = sum(
            candidate[ing] * INGREDIENT_COSTS[ing]
            for ing in INGREDIENTS
            if ing in INGREDIENT_COSTS
        )

        # Use the trained model to predict the mix's compressive strength
        input_data = pd.DataFrame([candidate[INGREDIENTS]])
        pred_strength = float(best_model.predict(input_data)[0])

        # Accept only mixes that satisfy the strength constraint
        if pred_strength >= target_strength and cost < best_cost:
            best_cost = cost
            best_mix = candidate[INGREDIENTS].to_dict()

    if best_mix is None:
        # Fallback: no candidate beat the target; return the average mix cost
        best_mix = average_mix[INGREDIENTS].to_dict()
        best_cost = sum(
            best_mix[ing] * INGREDIENT_COSTS[ing]
            for ing in INGREDIENTS
            if ing in INGREDIENT_COSTS
        )

    return best_mix, best_cost
