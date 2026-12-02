"""
Airlines Data Analytics: Master End-to-End Major Project Pipeline Runner
Executes the complete production-grade pipeline:
1. High-Fidelity BTS Flight Data Ingestion
2. PySpark Distributed Cleaning & Deduplication
3. PySpark Feature Engineering & Window Aggregations
4. Native Spark MLlib Distributed PCA Reconstruction & KMeans Outliers
5. Multi-Engine Anomaly Detection with SHAP XAI & FAA Economics
6. Rotational Cascading Delay Propagation Analysis (NetworkX)
7. Real-Time ADS-B Radar Streaming Micro-Batch Generation
8. Big Data Empirical Scalability Benchmarks
"""

import os
import sys
import time
import subprocess

def run_step(step_num, title, cmd):
    print("\n" + "=" * 70)
    print(f"⏩ [Stage {step_num}/7] {title}")
    print("=" * 70)
    t0 = time.time()
    res = subprocess.run(cmd, check=True)
    t1 = time.time()
    print(f"[✓] Stage {step_num} successfully completed in {t1 - t0:.2f} seconds.")

def main():
    py_exec = sys.executable
    print("*" * 70)
    print("🛫 AIRLINES MAJOR BIG DATA ANALYTICS: END-TO-END PIPELINE RUNNER")
    print("   Hadoop YARN | Apache Spark MLlib | SHAP XAI | Streamlit Command")
    print("*" * 70)
    total_start = time.time()

    raw_path = "dataset/raw/flights_2026.csv"
    cleaned_path = "dataset/processed/cleaned_flights.parquet"
    featured_path = "dataset/processed/featured_flights.parquet"

    # Stage 1: Dataset Generation
    if not os.path.exists(raw_path):
        run_step(
            1, "Generating High-Fidelity BTS Airline Dataset (50,000 Records)",
            [py_exec, "ingestion/generate_dataset.py", "--records", "50000", "--output", raw_path]
        )
    else:
        print(f"[1/7] Found existing raw dataset: {raw_path}")

    # Stage 2: PySpark Data Cleaning
    run_step(
        2, "PySpark Distributed Cleaning & Deduplication",
        [py_exec, "processing/data_cleaning.py", "--input", raw_path, "--output", cleaned_path]
    )

    # Stage 3: PySpark Feature Engineering
    run_step(
        3, "PySpark Window Functions & Route Baseline Engineering",
        [py_exec, "processing/feature_engineering.py", "--input", cleaned_path, "--output", featured_path]
    )

    # Stage 4: Native Spark MLlib PCA & KMeans Anomaly Pipeline
    run_step(
        4, "Native Spark MLlib Distributed PCA Reconstruction & KMeans Outlier Engine",
        [py_exec, "anomaly_detection/spark_mllib_anomaly.py", "--input", featured_path]
    )

    # Stage 5: Advanced Anomaly Detection + SHAP XAI + FAA Economics
    run_step(
        5, "Multi-Engine Detection with SHAP Feature Attribution & Financial Loss",
        [py_exec, "anomaly_detection/pipeline.py", "--input", featured_path]
    )

    # Stage 6: Real-Time ADS-B Stream Telemetry Packet
    run_step(
        6, "Simulating Real-Time ADS-B Radar Streaming Micro-Batch",
        [py_exec, "streaming/flight_stream_simulator.py"]
    )

    # Stage 7: Scalability Benchmarks (if not already generated)
    if not os.path.exists("output/reports/scalability_benchmark.json"):
        run_step(
            7, "Executing Big Data Scalability & Throughput Benchmarks",
            [py_exec, "benchmarks/scalability_benchmark.py"]
        )
    else:
        print("[7/7] Empirical scalability benchmark outputs already cached.")

    total_time = time.time() - total_start
    print("\n" + "*" * 70)
    print(f"🎉 ENTIRE MAJOR BIG DATA PIPELINE COMPLETED IN {total_time:.2f} SECONDS!")
    print("*" * 70)
    print("To launch the Enterprise Command Center Dashboard:")
    print("   streamlit run dashboard/app.py")
    print("*" * 70)

if __name__ == "__main__":
    main()
