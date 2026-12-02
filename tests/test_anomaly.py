"""
Unit tests for anomaly detection algorithms: Z-score, Isolation Forest, and Business Rules.
"""

import pytest
import numpy as np
import pandas as pd
from anomaly_detection.zscore import detect_zscore_anomalies
from anomaly_detection.isolation_forest import train_and_detect_isolation_forest
from anomaly_detection.business_rules import detect_rule_based_anomalies

def test_zscore_outlier_detection():
    # 4 normal flights (10 min), 1 extreme outlier (350 min)
    df = pd.DataFrame({
        "Flight_Number": [1, 2, 3, 4, 5],
        "ArrDelay": [10.0, 12.0, 11.0, 9.0, 350.0]
    })
    res = detect_zscore_anomalies(df, target_col="ArrDelay", threshold=1.5)
    assert res.loc[4, "IsAnomaly_ZScore"] == True, "Flight 5 must be flagged as Z-score anomaly"
    assert res.loc[0, "IsAnomaly_ZScore"] == False, "Flight 1 must be normal"

def test_isolation_forest_detection():
    df = pd.DataFrame({
        "Cancelled": [0] * 50,
        "DepDelay": [5.0] * 48 + [320.0, 350.0],
        "ArrDelay": [8.0] * 48 + [340.0, 370.0],
        "Distance": [1000.0] * 50,
        "FlightDuration": [150.0] * 50,
        "TaxiOut": [15.0] * 48 + [90.0, 95.0],
        "TaxiOutRatio": [0.1] * 48 + [0.6, 0.63],
        "DelayPercentage": [5.0] * 48 + [226.0, 246.0]
    })
    res, model = train_and_detect_isolation_forest(df, contamination=0.04)
    assert res.loc[48, "IsAnomaly_IF"] == True
    assert res.loc[49, "IsAnomaly_IF"] == True
    assert res.loc[0, "IsAnomaly_IF"] == False

def test_business_rules():
    df = pd.DataFrame({
        "Cancelled": [0, 0, 0],
        "FlightDate": ["2026-01-01"] * 3,
        "Origin": ["JFK", "JFK", "ORD"],
        "ArrDelay": [10.0, 220.0, 15.0],
        "TaxiOut": [15.0, 20.0, 85.0],
        "CRSElapsedTime": [150.0, 150.0, 120.0],
        "ActualElapsedTime": [155.0, 160.0, 130.0]
    })
    res = detect_rule_based_anomalies(df)
    # Flight 1: Extreme delay (> 180 min)
    assert res.loc[1, "IsAnomaly_Rule"] == True
    # Flight 2: Extreme taxi-out (> 60 min)
    assert res.loc[2, "IsAnomaly_Rule"] == True
    # Flight 0: Normal
    assert res.loc[0, "IsAnomaly_Rule"] == False
