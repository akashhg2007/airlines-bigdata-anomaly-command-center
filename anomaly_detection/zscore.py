"""
Airlines Data Analytics: Statistical Anomaly Detection (Z-Score)
Identifies univariate flight delay outliers using the standard normal deviation score:
Z = (x - mean) / std

Flags records where |Z| > threshold (typically 3.0).
"""

import numpy as np
import pandas as pd

def detect_zscore_anomalies(df, target_col="ArrDelay", threshold=3.0):
    """
    Apply Z-score anomaly detection on a specific numeric column.
    
    Parameters:
    - df: pandas DataFrame or PySpark converted to pandas
    - target_col: Column name to evaluate (default: ArrDelay)
    - threshold: Absolute Z-Score cutoff (default: 3.0)
    
    Returns:
    - DataFrame with additional columns:
      - ZScore_{target_col}
      - IsAnomaly_ZScore
      - ZScore_Reason
    """
    res = df.copy()
    
    # Filter valid non-cancelled values
    valid_mask = res[target_col].notna()
    series = res.loc[valid_mask, target_col].astype(float)
    
    mean_val = series.mean()
    std_val = series.std()
    
    if std_val == 0 or np.isnan(std_val):
        std_val = 1.0

    print(f"[Z-Score] Column: '{target_col}' | Mean: {mean_val:.2f} | StdDev: {std_val:.2f} | Threshold: {threshold}")

    z_scores = (res[target_col] - mean_val) / std_val
    res[f"ZScore_{target_col}"] = z_scores.round(3)
    
    # Flag anomalies
    is_anomaly = (res[f"ZScore_{target_col}"].abs() > threshold) & valid_mask
    res["IsAnomaly_ZScore"] = is_anomaly
    
    # Explainable reasons
    res["ZScore_Reason"] = np.where(
        is_anomaly,
        res[target_col].apply(lambda x: f"Delay of {x:.0f} min exceeds {threshold} std deviations (mean={mean_val:.0f}, std={std_val:.0f})"),
        ""
    )
    
    anomaly_count = is_anomaly.sum()
    print(f"[Z-Score] Flagged {anomaly_count:,} anomalies ({anomaly_count / max(1, len(res)) * 100:.2f}%)")
    return res

if __name__ == "__main__":
    # Self-test
    test_df = pd.DataFrame({
        "Flight_Number": [101, 202, 303, 404, 505],
        "ArrDelay": [10.0, 15.0, 12.0, 320.0, 18.0]
    })
    out = detect_zscore_anomalies(test_df, "ArrDelay", 2.0)
    print(out[["Flight_Number", "ArrDelay", "ZScore_ArrDelay", "IsAnomaly_ZScore", "ZScore_Reason"]])
