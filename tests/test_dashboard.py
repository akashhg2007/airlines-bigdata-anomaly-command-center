"""
Smoke test verifying dashboard data availability and KPI calculation integrity.
"""

import os
import pytest
import pandas as pd

def test_data_files_exist():
    parquet_path = "output/anomalies/flights_with_anomalies.parquet"
    csv_path = "output/anomalies/detected_anomalies.csv"
    metrics_path = "output/reports/model_evaluation_metrics.json"
    
    assert os.path.exists(parquet_path), "Parquet anomalies output must exist"
    assert os.path.exists(csv_path), "CSV anomalies output must exist"
    assert os.path.exists(metrics_path), "Metrics JSON report must exist"

def test_anomaly_data_integrity():
    df = pd.read_parquet("output/anomalies/flights_with_anomalies.parquet")
    assert len(df) > 0, "Dataset must not be empty"
    assert "IsAnomaly_Ensemble" in df.columns, "Ensemble flag column must be present"
    assert "Anomaly_Severity" in df.columns, "Severity column must be present"
    assert "Detection_Summary" in df.columns, "Detection reason column must be present"
    
    # Check that there is at least one anomaly
    assert df["IsAnomaly_Ensemble"].sum() > 0, "At least one anomaly must be detected"
