"""
Airlines Data Analytics: Machine Learning Anomaly Detection (Isolation Forest)
Detects multivariate anomalies in flight operational data using an Isolation Forest.

Identifies subtle combinations of abnormal departure/arrival delays,
extended tarmac taxi times, air duration detours, and distance discrepancies.
"""

import time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "DepDelay",
    "ArrDelay",
    "Distance",
    "FlightDuration",
    "TaxiOut",
    "TaxiOutRatio",
    "DelayPercentage"
]

def train_and_detect_isolation_forest(
    df,
    features=None,
    contamination=0.02,
    n_estimators=100,
    random_state=42
):
    """
    Train Isolation Forest and generate anomaly predictions and scores.
    
    Parameters:
    - df: Input pandas DataFrame
    - features: List of numeric feature columns (defaults to FEATURE_COLS)
    - contamination: Expected anomaly ratio (default: 0.02 = 2%)
    - n_estimators: Number of isolation trees (default: 100)
    
    Returns:
    - df with added columns:
      - AnomalyScore_IF (higher = more anomalous)
      - IsAnomaly_IF (boolean)
      - IF_Reason (human-readable explanation)
    """
    start_time = time.time()
    res = df.copy()
    features = features or FEATURE_COLS

    # Filter out cancelled flights for flight operation feature evaluation
    valid_mask = (res["Cancelled"] == 0) if "Cancelled" in res.columns else pd.Series(True, index=res.index)
    
    # Prepare feature matrix X
    X_sub = res.loc[valid_mask, features].copy()
    
    # Impute any residual NaNs with column medians
    for col in features:
        if col in X_sub.columns:
            median_val = X_sub[col].median()
            X_sub[col] = X_sub[col].fillna(median_val if not np.isnan(median_val) else 0.0)
        else:
            X_sub[col] = 0.0

    print(f"[Isolation Forest] Fitting on {len(X_sub):,} records with {len(features)} features...")
    print(f"[Isolation Forest] Features: {features} | Contamination: {contamination}")

    # Standardize features for numerical stability
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)

    # Train Isolation Forest
    model = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_scaled)

    # Predictions: 1 for normal, -1 for anomaly
    raw_preds = model.predict(X_scaled)
    # Decision function: lower values mean more anomalous. We invert it so higher = more anomalous
    raw_scores = -model.decision_function(X_scaled)
    # Scale anomaly score to 0 - 100 range for dashboard presentation
    min_s, max_s = raw_scores.min(), raw_scores.max()
    norm_scores = ((raw_scores - min_s) / max(1e-6, (max_s - min_s)) * 100.0).round(2)

    # Populate results
    res["AnomalyScore_IF"] = 0.0
    res["IsAnomaly_IF"] = False
    res["IF_Reason"] = ""

    is_anomaly_mask = (raw_preds == -1)
    res.loc[valid_mask, "AnomalyScore_IF"] = norm_scores
    res.loc[valid_mask, "IsAnomaly_IF"] = is_anomaly_mask

    # Generate explainable reasons for flagged records
    reasons = []
    for idx, row in X_sub[is_anomaly_mask].iterrows():
        r_parts = []
        if row["ArrDelay"] > 120:
            r_parts.append(f"Severe ArrDelay ({row['ArrDelay']:.0f}m)")
        elif row["DepDelay"] > 120:
            r_parts.append(f"Severe DepDelay ({row['DepDelay']:.0f}m)")
        
        if row["TaxiOut"] > 60:
            r_parts.append(f"Abnormal TaxiOut ({row['TaxiOut']:.0f}m)")
        
        if row["TaxiOutRatio"] > 0.4:
            r_parts.append(f"High Taxi/Duration ratio ({row['TaxiOutRatio']:.2f})")
        
        if row["DelayPercentage"] > 80:
            r_parts.append(f"Delay is {row['DelayPercentage']:.0f}% of flight duration")

        if not r_parts:
            r_parts.append(f"Unusual multivariate combination (score: {norm_scores[len(reasons)]:.1f})")
            
        reasons.append("; ".join(r_parts))

    res.loc[res.index[valid_mask][is_anomaly_mask], "IF_Reason"] = reasons

    elapsed = time.time() - start_time
    anomaly_count = is_anomaly_mask.sum()
    print(f"[Isolation Forest] Completed in {elapsed:.2f}s.")
    print(f"[Isolation Forest] Identified {anomaly_count:,} anomalies ({anomaly_count / len(X_sub) * 100:.2f}%)")

    return res, model

if __name__ == "__main__":
    # Quick self-test
    np.random.seed(42)
    sample_df = pd.DataFrame({
        "Cancelled": [0, 0, 0, 0, 0],
        "DepDelay": [5.0, 10.0, 8.0, 310.0, 12.0],
        "ArrDelay": [10.0, 12.0, 6.0, 335.0, 14.0],
        "Distance": [800.0, 950.0, 600.0, 800.0, 1100.0],
        "FlightDuration": [120.0, 140.0, 100.0, 145.0, 160.0],
        "TaxiOut": [15.0, 18.0, 14.0, 22.0, 16.0],
        "TaxiOutRatio": [0.12, 0.13, 0.14, 0.15, 0.10],
        "DelayPercentage": [8.0, 8.5, 6.0, 230.0, 8.7]
    })
    res_df, _ = train_and_detect_isolation_forest(sample_df, contamination=0.2)
    print(res_df[["DepDelay", "ArrDelay", "AnomalyScore_IF", "IsAnomaly_IF", "IF_Reason"]])
