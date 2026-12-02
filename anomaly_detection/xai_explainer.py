"""
Airlines Data Analytics: Explainable AI (XAI) via SHAP
Provides mathematical feature attribution for every detected anomaly.
Uncovers *why* an anomaly was flagged by computing Shapley feature contributions.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import shap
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

def generate_shap_attributions(df, model, features=None, sample_size=2000):
    """
    Compute SHAP TreeExplainer values for Isolation Forest anomaly predictions.
    
    Returns:
    - updated df with SHAP Top Drivers columns
    - global feature importance dict
    """
    features = features or FEATURE_COLS
    print(f"\n[XAI] Initializing SHAP TreeExplainer for {len(features)} features...")
    
    # Filter active flights
    valid_mask = (df["Cancelled"] == 0) if "Cancelled" in df.columns else pd.Series(True, index=df.index)
    X = df.loc[valid_mask, features].fillna(0.0).copy()

    # Scale using StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Use a background sample for TreeExplainer baseline
    background_size = min(300, len(X))
    bg_sample = X_scaled[:background_size]

    explainer = shap.TreeExplainer(model, data=bg_sample)
    
    # Calculate SHAP values for anomalies
    anomaly_indices = df.index[df.get("IsAnomaly_IF", pd.Series(False, index=df.index)) & valid_mask]
    
    print(f"[XAI] Computing SHAP values for {len(anomaly_indices):,} anomalous flights...")
    
    if len(anomaly_indices) > 0:
        # Get positional indices in X_scaled
        pos_indices = [df.index[valid_mask].get_loc(idx) for idx in anomaly_indices]
        X_anom = X_scaled[pos_indices]
        
        # In shap for IsolationForest, positive values push towards anomaly (-1 prediction)
        shap_values = explainer.shap_values(X_anom)
        
        # In case shap_values is a list (e.g. for multiple outputs), extract appropriate array
        if isinstance(shap_values, list):
            sv = shap_values[0]
        else:
            sv = shap_values

        # Global feature importance (mean absolute SHAP across anomalies)
        global_imp = np.abs(sv).mean(axis=0)
        total_imp = np.sum(global_imp) if np.sum(global_imp) > 0 else 1.0
        feature_importance = {
            f: round(float(imp / total_imp * 100), 2)
            for f, imp in zip(features, global_imp)
        }
        # Sort descending
        feature_importance = dict(sorted(feature_importance.items(), key=lambda item: item[1], reverse=True))

        # Assign individual top 3 driving features per anomaly
        df["XAI_PrimaryDriver"] = ""
        df["XAI_SecondaryDriver"] = ""
        df["XAI_AttributionSummary"] = ""

        prim_list = []
        sec_list = []
        summary_list = []

        for i, idx in enumerate(anomaly_indices):
            row_shap = sv[i]
            # Sort features by absolute contribution
            sorted_feat_idx = np.argsort(np.abs(row_shap))[::-1]
            
            top1_f = features[sorted_feat_idx[0]]
            top1_val = row_shap[sorted_feat_idx[0]]
            top2_f = features[sorted_feat_idx[1]]
            top2_val = row_shap[sorted_feat_idx[1]]

            prim_str = f"{top1_f} ({top1_val:+.2f})"
            sec_str = f"{top2_f} ({top2_val:+.2f})"
            summary_str = f"Major risk drivers: {top1_f} and {top2_f}"

            prim_list.append(prim_str)
            sec_list.append(sec_str)
            summary_list.append(summary_str)

        df.loc[anomaly_indices, "XAI_PrimaryDriver"] = prim_list
        df.loc[anomaly_indices, "XAI_SecondaryDriver"] = sec_list
        df.loc[anomaly_indices, "XAI_AttributionSummary"] = summary_list

        print("[XAI] Global Anomaly Feature Importance (% impact):")
        for f, pct in feature_importance.items():
            print(f"    - {f:<18}: {pct:.2f}%")

        return df, feature_importance
    else:
        print("[XAI] No anomalies found to explain.")
        return df, {}

if __name__ == "__main__":
    from anomaly_detection.isolation_forest import train_and_detect_isolation_forest
    test_df = pd.DataFrame({
        "Cancelled": [0] * 30,
        "DepDelay": [5.0] * 28 + [320.0, 10.0],
        "ArrDelay": [8.0] * 28 + [340.0, 20.0],
        "Distance": [1000.0] * 30,
        "FlightDuration": [150.0] * 30,
        "TaxiOut": [15.0] * 28 + [25.0, 110.0],
        "TaxiOutRatio": [0.1] * 28 + [0.16, 0.73],
        "DelayPercentage": [5.0] * 28 + [226.0, 13.0]
    })
    res_df, model = train_and_detect_isolation_forest(test_df, contamination=0.1)
    explained_df, imp = generate_shap_attributions(res_df, model)
    print(explained_df[["ArrDelay", "TaxiOut", "XAI_PrimaryDriver", "XAI_SecondaryDriver"]].tail(2))
