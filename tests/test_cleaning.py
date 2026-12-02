"""
Unit tests for data cleaning logic and invariants.
"""

import pytest
import pandas as pd
import numpy as np

def test_cancellation_semantics():
    """Verify cancelled flights do not have 0-minute delay imputed."""
    df = pd.DataFrame({
        "FlightDate": ["2026-01-01", "2026-01-01"],
        "Airline": ["AA", "DL"],
        "Flight_Number": [101, 202],
        "Origin": ["JFK", "ATL"],
        "CRSDepTime": [1000, 1200],
        "Distance": [1000, 800],
        "Cancelled": [1, 0],
        "DepDelay": [np.nan, np.nan],
        "ArrDelay": [np.nan, np.nan]
    })
    
    # Cleaning rule: cancelled flights maintain NaN for ArrDelay
    df["ArrDelay"] = np.where(df["Cancelled"] == 1, np.nan, df["ArrDelay"].fillna(0))
    
    assert pd.isna(df.loc[0, "ArrDelay"]), "Cancelled flight must preserve NaN for ArrDelay"
    assert df.loc[1, "ArrDelay"] == 0, "Normal flight with missing ArrDelay should default to 0"

def test_deduplication():
    """Verify composite key removes exact duplicate operational logs."""
    df = pd.DataFrame({
        "FlightDate": ["2026-01-01", "2026-01-01", "2026-01-02"],
        "Airline": ["AA", "AA", "AA"],
        "Flight_Number": [101, 101, 101],
        "Origin": ["JFK", "JFK", "JFK"],
        "CRSDepTime": [800, 800, 800],
        "ArrDelay": [10.0, 10.0, 15.0]
    })
    dedup = df.drop_duplicates(subset=["FlightDate", "Airline", "Flight_Number", "Origin", "CRSDepTime"])
    assert len(dedup) == 2, f"Expected 2 unique flights, got {len(dedup)}"
