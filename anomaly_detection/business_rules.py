"""
Airlines Data Analytics: Business Rule-Based Anomaly Detection
Applies domain-specific aviation operational heuristics to detect operational anomalies.

Rules:
1. Extreme Delay: ArrDelay > 180 min
2. Excessive Tarmac / Taxi-Out: TaxiOut > 60 min (FAA tarmac limit risk)
3. Significant Flight Duration Detour: ActualElapsedTime > 1.8 * CRSElapsedTime
4. High Cancellation Spike: Origin Airport cancellation rate > 15% in a single day
"""

import numpy as np
import pandas as pd

def detect_rule_based_anomalies(df):
    """
    Apply business rules to flag anomalies and provide specific aviation reasoning.
    
    Parameters:
    - df: Input pandas DataFrame
    
    Returns:
    - df with added columns:
      - IsAnomaly_Rule (boolean)
      - Rule_Reason (string)
      - Rule_Violations (list of violated rule names)
    """
    res = df.reset_index(drop=True).copy()
    
    # 1. Extreme Delay Rule (> 180 mins)
    rule_delay = (res["ArrDelay"] > 180) & (res["Cancelled"] == 0)
    
    # 2. Excessive Taxi-Out Rule (> 60 mins)
    rule_taxi = (res["TaxiOut"] > 60) & (res["Cancelled"] == 0)
    
    # 3. Route Duration Detour Rule (Actual > 1.8 * Scheduled)
    if "CRSElapsedTime" in res.columns and "ActualElapsedTime" in res.columns:
        rule_detour = (
            (res["ActualElapsedTime"] > 1.8 * res["CRSElapsedTime"]) & 
            (res["ActualElapsedTime"] > 60) & 
            (res["Cancelled"] == 0)
        )
    else:
        rule_detour = pd.Series(False, index=res.index)
        
    # 4. Airport Cancellation Spike (> 15% cancellation rate for Origin on that FlightDate)
    if "FlightDate" in res.columns and "Origin" in res.columns and "Cancelled" in res.columns:
        daily_cancels = res.groupby(["FlightDate", "Origin"])["Cancelled"].transform("mean")
        rule_cancel_spike = (daily_cancels > 0.15) & (res["Cancelled"] == 1)
    else:
        rule_cancel_spike = pd.Series(False, index=res.index)

    # Composite rule flag
    is_anomaly_rule = rule_delay | rule_taxi | rule_detour | rule_cancel_spike
    res["IsAnomaly_Rule"] = is_anomaly_rule

    # Construct explainable violation messages
    reasons = []
    for i in range(len(res)):
        row = res.iloc[i]
        violations = []
        if rule_delay.iloc[i]:
            violations.append(f"Extreme Delay ({row['ArrDelay']:.0f} min > 180 min)")
        if rule_taxi.iloc[i]:
            violations.append(f"Severe Taxi-Out ({row['TaxiOut']:.0f} min > 60 min)")
        if rule_detour.iloc[i]:
            violations.append(f"Duration Detour ({row['ActualElapsedTime']:.0f}m vs scheduled {row['CRSElapsedTime']:.0f}m)")
        if rule_cancel_spike.iloc[i]:
            violations.append(f"Airport Ground Stop / Cancellation Spike (>15% at {row['Origin']})")
            
        reasons.append("; ".join(violations))

    res["Rule_Reason"] = reasons
    anomaly_count = is_anomaly_rule.sum()
    print(f"[Business Rules] Flagged {anomaly_count:,} anomalies ({anomaly_count / len(res) * 100:.2f}%)")
    return res

if __name__ == "__main__":
    test_df = pd.DataFrame({
        "Cancelled": [0, 0, 0, 1],
        "FlightDate": ["2026-01-01"] * 4,
        "Origin": ["JFK", "JFK", "ORD", "JFK"],
        "ArrDelay": [10.0, 240.0, 15.0, np.nan],
        "TaxiOut": [15.0, 20.0, 85.0, np.nan],
        "CRSElapsedTime": [180.0, 180.0, 120.0, 180.0],
        "ActualElapsedTime": [185.0, 190.0, 130.0, np.nan]
    })
    out = detect_rule_based_anomalies(test_df)
    print(out[["Origin", "ArrDelay", "TaxiOut", "IsAnomaly_Rule", "Rule_Reason"]])
