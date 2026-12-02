"""
Airlines Data Analytics: Aviation Financial Loss & Cascading Delay Propagation
Implements FAA Standard Economic Cost Models and NetworkX Graph Analysis
to model rotational ripple effects across tail numbers (aircraft schedules).
"""

import os
import json
import numpy as np
import pandas as pd
import networkx as nx

# FAA Economic Cost Parameters (2024-2026 inflation-adjusted)
AIRLINE_COST_PER_MIN = 101.42  # Fuel, crew, airframe maintenance, ramp costs
PASSENGER_COST_PER_MIN = 47.30 # Lost passenger productivity & compensation
TOTAL_COST_PER_MIN = AIRLINE_COST_PER_MIN + PASSENGER_COST_PER_MIN

def calculate_financial_loss(df):
    """
    Calculate dollar financial losses from flight delays according to FAA economics.
    """
    res = df.copy()
    valid_delays = res["ArrDelay"].clip(lower=0).fillna(0.0)
    
    res["Direct_Airline_Cost_USD"] = (valid_delays * AIRLINE_COST_PER_MIN).round(2)
    res["Passenger_Time_Cost_USD"] = (valid_delays * PASSENGER_COST_PER_MIN).round(2)
    res["Total_Financial_Loss_USD"] = (valid_delays * TOTAL_COST_PER_MIN).round(2)
    
    total_loss = float(res["Total_Financial_Loss_USD"].sum())
    
    # Anomaly-specific loss
    if "IsAnomaly_Ensemble" in res.columns:
        anomaly_loss = float(res.loc[res["IsAnomaly_Ensemble"], "Total_Financial_Loss_USD"].sum())
    else:
        anomaly_loss = float(res.loc[valid_delays > 180, "Total_Financial_Loss_USD"].sum())
        
    print(f"\n[Financial Engine] Total Network Delay Loss:   ${total_loss:,.2f}")
    print(f"[Financial Engine] Losses Caused by Anomalies: ${anomaly_loss:,.2f} ({anomaly_loss/max(1, total_loss)*100:.1f}%)")
    return res, total_loss, anomaly_loss

def analyze_cascading_propagation(df, min_turnaround_mins=45):
    """
    Model cascading delay ripple effects across shared aircraft tail numbers using NetworkX.
    """
    print(f"\n[Propagation Graph] Constructing rotational aircraft flight graphs (Tail_Number)...")
    res = df.copy()
    
    # Ensure datetime sorting
    if "FlightDate" in res.columns and "CRSDepTime" in res.columns:
        res = res.sort_values(by=["Tail_Number", "FlightDate", "CRSDepTime"]).reset_index(drop=True)
    
    G = nx.DiGraph()
    ripple_counts = {idx: 0 for idx in res.index}
    compounded_delays = {idx: 0.0 for idx in res.index}

    # Group by Tail_Number to detect sequential legs
    for tail_num, group in res.groupby("Tail_Number"):
        if len(group) < 2 or tail_num == "" or pd.isna(tail_num):
            continue
            
        prev_row = None
        prev_idx = None
        
        for idx, row in group.iterrows():
            if prev_row is not None:
                # If previous flight was on the same date and arrived late
                if prev_row["FlightDate"] == row["FlightDate"]:
                    prev_arr_delay = max(0, prev_row.get("ArrDelay", 0))
                    curr_dep_delay = max(0, row.get("DepDelay", 0))
                    
                    # If previous flight was an anomaly with significant arrival delay
                    # and subsequent flight experienced reactionary departure delay
                    if prev_arr_delay > 45 and curr_dep_delay > 15:
                        G.add_edge(prev_idx, idx, delay_passed=min(prev_arr_delay, curr_dep_delay))
                        ripple_counts[prev_idx] += 1
                        compounded_delays[prev_idx] += curr_dep_delay
                        
            prev_row = row
            prev_idx = idx

    res["Downstream_Flights_Disrupted"] = [ripple_counts.get(i, 0) for i in res.index]
    res["Compounded_Reactionary_Delay"] = [compounded_delays.get(i, 0.0) for i in res.index]
    res["Cascading_Financial_Damage_USD"] = (res["Compounded_Reactionary_Delay"] * TOTAL_COST_PER_MIN).round(2)

    total_edges = G.number_of_edges()
    print(f"[Propagation Graph] Detected {total_edges:,} cascading reactionary delay linkages.")
    
    # Top Patient Zero flights (anomalies that initiated the worst downstream chain reactions)
    patient_zero_df = res[res["Downstream_Flights_Disrupted"] > 0].sort_values(
        by="Cascading_Financial_Damage_USD", ascending=False
    ).head(10)

    return res, G, patient_zero_df

def run_cascading_financial_pipeline(input_path, output_path=None):
    if input_path.endswith(".parquet"):
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path)

    df_financial, total_loss, anomaly_loss = calculate_financial_loss(df)
    df_analyzed, graph, top_patient_zero = analyze_cascading_propagation(df_financial)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if output_path.endswith(".parquet"):
            df_analyzed.to_parquet(output_path, index=False)
        else:
            df_analyzed.to_csv(output_path, index=False)
        print(f"[✓] Cascading financial analysis exported to: {output_path}")

    return df_analyzed, total_loss, anomaly_loss, top_patient_zero

if __name__ == "__main__":
    test_data = "output/anomalies/flights_with_anomalies.parquet"
    if os.path.exists(test_data):
        run_cascading_financial_pipeline(test_data, "output/anomalies/flights_with_cascading_analysis.parquet")
    else:
        print("Run anomaly pipeline first.")
