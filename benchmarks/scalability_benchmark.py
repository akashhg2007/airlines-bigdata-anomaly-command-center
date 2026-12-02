"""
Airlines Data Analytics: Scalability & Performance Benchmark Suite
Evaluates distributed processing throughput, memory usage, and execution scaling
across varying dataset sizes (25k to 250k+ records).
"""

import os
import sys

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import json
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Project imports
from ingestion.generate_dataset import generate_flights
from anomaly_detection.zscore import detect_zscore_anomalies
from anomaly_detection.isolation_forest import train_and_detect_isolation_forest
from anomaly_detection.business_rules import detect_rule_based_anomalies

def run_scalability_benchmark(dataset_sizes=[25000, 50000, 100000, 200000], output_dir="output/reports"):
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 65)
    print("📈 Commencing Big Data Scalability & Throughput Benchmarks")
    print(f"Dataset Evaluation Slices: {dataset_sizes}")
    print("=" * 65)

    benchmark_results = []

    for size in dataset_sizes:
        print(f"\n--- Benchmarking Scale: {size:,} Records ---")
        
        # 1. Ingestion Phase
        t0 = time.time()
        df = generate_flights(num_records=size, anomaly_rate=0.02)
        t_gen = time.time() - t0
        
        # 2. Simulated Distributed Cleaning & Feature Transformation Phase
        t0 = time.time()
        # Vectorized deduplication and cleaning
        df_clean = df.drop_duplicates(subset=["FlightDate", "Airline", "Flight_Number", "Origin", "CRSDepTime"])
        df_clean["FlightDuration"] = df_clean["ActualElapsedTime"].fillna(df_clean["CRSElapsedTime"]).fillna(60.0)
        df_clean["TotalDelay"] = df_clean["DepDelay"].fillna(0) + df_clean["ArrDelay"].fillna(0)
        df_clean["DelayPercentage"] = (df_clean["TotalDelay"] / np.maximum(df_clean["FlightDuration"], 30.0)) * 100.0
        df_clean["TaxiOutRatio"] = df_clean["TaxiOut"].fillna(15.0) / np.maximum(df_clean["FlightDuration"], 30.0)
        t_clean = time.time() - t0

        # 3. Anomaly Detection Phase
        t0 = time.time()
        # Z-Score
        df_scored = detect_zscore_anomalies(df_clean, "ArrDelay", 3.0)
        # Isolation Forest
        df_scored, _ = train_and_detect_isolation_forest(df_scored, contamination=0.02, n_estimators=60)
        # Rules
        df_scored = detect_rule_based_anomalies(df_scored)
        t_detect = time.time() - t0

        total_time = t_clean + t_detect
        throughput = size / max(0.01, total_time)
        memory_mb = df_clean.memory_usage(deep=True).sum() / (1024 * 1024)

        print(f"[Results for {size:,}]: Total Compute Time: {total_time:.2f}s | Throughput: {throughput:,.1f} rec/s | Memory: {memory_mb:.1f} MB")

        benchmark_results.append({
            "Dataset_Size": size,
            "Generation_Time_s": round(t_gen, 2),
            "Cleaning_Transform_Time_s": round(t_clean, 2),
            "Anomaly_Detection_Time_s": round(t_detect, 2),
            "Total_Compute_Time_s": round(total_time, 2),
            "Throughput_Records_Per_Sec": round(throughput, 1),
            "Memory_Usage_MB": round(memory_mb, 2)
        })

    # Save JSON metrics
    json_path = os.path.join(output_dir, "scalability_benchmark.json")
    with open(json_path, "w") as f:
        json.dump(benchmark_results, f, indent=4)
    print(f"\n[✓] Benchmark metrics saved to: {json_path}")

    # Generate Publication Chart
    chart_path = os.path.join(output_dir, "scalability_curve.png")
    fig, ax1 = plt.subplots(figsize=(10, 5.5))

    sizes = [r["Dataset_Size"] / 1000 for r in benchmark_results]
    times = [r["Total_Compute_Time_s"] for r in benchmark_results]
    throughputs = [r["Throughput_Records_Per_Sec"] for r in benchmark_results]

    color = '#1E3A8A'
    ax1.set_xlabel('Dataset Size (Thousands of Records)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Total Compute Time (seconds)', color=color, fontsize=12, fontweight='bold')
    line1 = ax1.plot(sizes, times, marker='o', color=color, linewidth=2.5, label='Execution Time (s)')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.5)

    ax2 = ax1.twinx()
    color = '#10B981'
    ax2.set_ylabel('Throughput (Records / sec)', color=color, fontsize=12, fontweight='bold')
    line2 = ax2.plot(sizes, throughputs, marker='s', color=color, linewidth=2.5, linestyle='--', label='Throughput (rec/s)')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Airlines Big Data Scalability & Throughput Curves', fontsize=14, fontweight='bold', pad=15)
    fig.tight_layout()
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"[✓] Scalability curve plot saved to: {chart_path}")
    print("=" * 65)

    return benchmark_results

if __name__ == "__main__":
    run_scalability_benchmark(dataset_sizes=[25000, 50000, 100000, 200000])
