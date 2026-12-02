"""
Airlines Data Analytics: Advanced Unified Anomaly Detection & Intelligence Pipeline
Integrates:
1. Multi-Engine Anomaly Detection (Isolation Forest, Z-Score, Business Rules)
2. Explainable AI (SHAP Shapley Feature Attribution)
3. FAA Economic Financial Loss Modeling ($ USD)
4. Cascading Rotational Delay Propagation Analysis (NetworkX)
5. Geospatial Airport Coordinate Enrichment for 3D Flight Radar Maps
"""

import os
import sys

# Ensure project root is in PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import time
import argparse
import pandas as pd
import numpy as np

# Import detection and analytics engines
from anomaly_detection.zscore import detect_zscore_anomalies
from anomaly_detection.isolation_forest import train_and_detect_isolation_forest
from anomaly_detection.business_rules import detect_rule_based_anomalies
from anomaly_detection.xai_explainer import generate_shap_attributions
from analytics.cascading_delay_analyzer import calculate_financial_loss, analyze_cascading_propagation

AIRPORT_COORDS = {
    "JFK": (-73.7781, 40.6413),
    "ATL": (-84.4277, 33.6407),
    "ORD": (-87.9073, 41.9742),
    "DFW": (-97.0403, 32.8998),
    "LAX": (-118.4085, 33.9416),
    "SFO": (-122.3790, 37.6213),
    "DEN": (-104.6737, 39.8561),
    "BOS": (-71.0096, 42.3656),
    "SEA": (-122.3088, 47.4502),
    "MIA": (-80.2870, 25.7959),
}

def enrich_geospatial_coordinates(df):
    """Enrich records with origin and destination longitude/latitude."""
    orig_lons = [AIRPORT_COORDS.get(code, (-98.5795, 39.8283))[0] for code in df["Origin"]]
    orig_lats = [AIRPORT_COORDS.get(code, (-98.5795, 39.8283))[1] for code in df["Origin"]]
    dest_lons = [AIRPORT_COORDS.get(code, (-98.5795, 39.8283))[0] for code in df["Dest"]]
    dest_lats = [AIRPORT_COORDS.get(code, (-98.5795, 39.8283))[1] for code in df["Dest"]]

    df["Origin_Lon"] = orig_lons
    df["Origin_Lat"] = orig_lats
    df["Dest_Lon"] = dest_lons
    df["Dest_Lat"] = dest_lats
    return df

def run_advanced_anomaly_pipeline(input_path, output_dir="output/anomalies", report_dir="output/reports", contamination=0.02):
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    print("=" * 70)
    print("🚀 Airlines Advanced Major Big Data Anomaly Detection Pipeline")
    print(f"Input:       {input_path}")
    print(f"Output Dir:  {output_dir}")
    print(f"Report Dir:  {report_dir}")
    print("=" * 70)

    # 1. Load Dataset
    if input_path.endswith(".parquet"):
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path)

    total_records = len(df)
    print(f"\n[1/6] Ingested {total_records:,} flight records.")

    # 2. Execute Anomaly Engines
    print("\n[2/6] Running Statistical Z-Score Detection...")
    df = detect_zscore_anomalies(df, target_col="ArrDelay", threshold=3.0)

    print("\n[3/6] Running Isolation Forest Multivariate ML Detection...")
    df, if_model = train_and_detect_isolation_forest(df, contamination=contamination)

    print("\n[4/6] Running Aviation Domain Business Rules Detection...")
    df = detect_rule_based_anomalies(df)

    # 3. Ensemble Synthesis & Severity Categorization
    print("\n[5/6] Synthesizing Multi-Method Consensus & Severity...")
    votes = (
        df["IsAnomaly_ZScore"].astype(int) +
        df["IsAnomaly_IF"].astype(int) +
        df["IsAnomaly_Rule"].astype(int)
    )
    df["Anomaly_VoteCount"] = votes
    df["IsAnomaly_Ensemble"] = votes > 0

    def categorize_severity(row):
        v = row["Anomaly_VoteCount"]
        if v >= 2:
            return "Critical (Multi-Method Consensus)"
        elif row["IsAnomaly_IF"]:
            return "High (ML Isolation Forest)"
        elif row["IsAnomaly_ZScore"]:
            return "Medium (Statistical Z-Score)"
        elif row["IsAnomaly_Rule"]:
            return "Medium (Domain Rule Violation)"
        else:
            return "Normal"

    df["Anomaly_Severity"] = df.apply(categorize_severity, axis=1)

    def assemble_reason(row):
        parts = []
        if row["IsAnomaly_IF"] and row.get("IF_Reason"):
            parts.append(f"[ML]: {row['IF_Reason']}")
        if row["IsAnomaly_ZScore"] and row.get("ZScore_Reason"):
            parts.append(f"[Stat]: {row['ZScore_Reason']}")
        if row["IsAnomaly_Rule"] and row.get("Rule_Reason"):
            parts.append(f"[Rule]: {row['Rule_Reason']}")
        return " | ".join(parts) if parts else "Normal flight operations"

    df["Detection_Summary"] = df.apply(assemble_reason, axis=1)

    # 4. Advanced XAI (SHAP Feature Attribution)
    print("\n[6/6] Computing Explainable AI (XAI) SHAP Attributions & Aviation Economics...")
    df, feature_importance = generate_shap_attributions(df, if_model)

    # 5. Financial Economics & Cascading Delay Propagation
    df, total_loss, anomaly_loss = calculate_financial_loss(df)
    df, graph, patient_zero_df = analyze_cascading_propagation(df)

    # 6. Geospatial Enrichment
    df = enrich_geospatial_coordinates(df)

    # 7. Model Evaluation Metrics
    metrics = {}
    if "GroundTruthLabel" in df.columns:
        y_true = df["GroundTruthLabel"].str.startswith("ANOMALY").fillna(False).astype(int)
        y_pred = df["IsAnomaly_Ensemble"].astype(int)

        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())

        precision = tp / max(1, (tp + fp))
        recall = tp / max(1, (tp + fn))
        f1 = 2 * (precision * recall) / max(1e-6, (precision + recall))
        accuracy = (tp + tn) / max(1, len(df))

        metrics = {
            "Total_Records": total_records,
            "Ground_Truth_Anomalies": int(y_true.sum()),
            "Detected_Anomalies": int(y_pred.sum()),
            "True_Positives": tp,
            "False_Positives": fp,
            "False_Negatives": fn,
            "True_Negatives": tn,
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1_Score": round(f1, 4),
            "Accuracy": round(accuracy, 4),
            "Isolation_Forest_Detections": int(df["IsAnomaly_IF"].sum()),
            "ZScore_Detections": int(df["IsAnomaly_ZScore"].sum()),
            "Business_Rule_Detections": int(df["IsAnomaly_Rule"].sum()),
            "Multi_Method_Consensus": int((votes >= 2).sum()),
            "Total_Network_Financial_Loss_USD": round(total_loss, 2),
            "Anomaly_Financial_Loss_USD": round(anomaly_loss, 2),
            "Cascading_Reactionary_Edges": int(graph.number_of_edges()),
            "XAI_Global_Feature_Importance": feature_importance
        }

        print("\n" + "-" * 50)
        print("📊 Formal Academic Evaluation Benchmarks")
        print("-" * 50)
        print(f"Precision:      {precision * 100:.2f}%")
        print(f"Recall:         {recall * 100:.2f}%")
        print(f"F1-Score:       {f1 * 100:.2f}%")
        print(f"Accuracy:       {accuracy * 100:.2f}%")
        print(f"Financial Loss: ${anomaly_loss:,.2f} USD")

    # 8. Export Files
    anomalies_only = df[df["IsAnomaly_Ensemble"]].sort_values(by="AnomalyScore_IF", ascending=False)
    
    all_output_parquet = os.path.join(output_dir, "flights_with_anomalies.parquet")
    anomalies_csv = os.path.join(output_dir, "detected_anomalies.csv")
    patient_zero_csv = os.path.join(output_dir, "patient_zero_cascading_anomalies.csv")
    
    df.to_parquet(all_output_parquet, index=False)
    anomalies_only.to_csv(anomalies_csv, index=False)
    patient_zero_df.to_csv(patient_zero_csv, index=False)

    # Metrics JSON
    metrics_path = os.path.join(report_dir, "model_evaluation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # Summary Report Markdown
    elapsed = time.time() - start_time
    report_md_path = os.path.join(report_dir, "anomaly_summary_report.md")
    with open(report_md_path, "w") as f:
        f.write(f"""# Airlines Big Data Analytics: Advanced Intelligence Report

**Execution Timestamp:** {time.strftime('%Y-%m-%d %H:%M:%S')}  
**Total Records Analyzed:** {total_records:,}  
**Detected Anomalies:** {len(anomalies_only):,} ({len(anomalies_only)/total_records*100:.2f}%)  
**Total Estimated Economic Disruption:** ${anomaly_loss:,.2f} USD  
**Pipeline Runtime:** {elapsed:.2f} seconds  

---

## 1. Multi-Engine Detection Statistics

| Engine | Flagged Count | Proportion |
|---|---|---|
| **Isolation Forest (ML)** | {int(df['IsAnomaly_IF'].sum()):,} | {df['IsAnomaly_IF'].mean()*100:.2f}% |
| **Statistical Z-Score (|Z| > 3)** | {int(df['IsAnomaly_ZScore'].sum()):,} | {df['IsAnomaly_ZScore'].mean()*100:.2f}% |
| **Aviation Business Rules** | {int(df['IsAnomaly_Rule'].sum()):,} | {df['IsAnomaly_Rule'].mean()*100:.2f}% |
| **Critical Consensus (>= 2 Engines)** | {int((votes >= 2).sum()):,} | {(votes >= 2).mean()*100:.2f}% |

---

## 2. Explainable AI (SHAP) Global Feature Importance

| Feature | Relative Attribution (%) |
|---|---|
""")
        for feat, pct in feature_importance.items():
            f.write(f"| **{feat}** | {pct:.2f}% |\n")

        f.write(f"""
---

## 3. Formal Academic Model Benchmarks

- **Precision:** {metrics.get('Precision', 0.0)*100:.2f}%
- **Recall:** {metrics.get('Recall', 0.0)*100:.2f}%
- **F1-Score:** {metrics.get('F1_Score', 0.0)*100:.2f}%
- **Accuracy:** {metrics.get('Accuracy', 0.0)*100:.2f}%
- **Reactionary Cascading Linkages:** {metrics.get('Cascading_Reactionary_Edges', 0):,}
""")

    print(f"\n[✓] Advanced Intelligence Export Complete in {elapsed:.2f}s!")
    print(f"    - Parquet dataset:     {all_output_parquet}")
    print(f"    - Flagged anomalies:   {anomalies_csv}")
    print(f"    - Patient Zero delays: {patient_zero_csv}")
    print(f"    - Metrics & XAI JSON:  {metrics_path}")
    print(f"    - Executive Summary:   {report_md_path}")
    print("=" * 70)

    return df

def main():
    parser = argparse.ArgumentParser(description="Run Advanced Anomaly Detection Pipeline")
    parser.add_argument("--input", type=str, default="dataset/processed/featured_flights.parquet")
    parser.add_argument("--output-dir", type=str, default="output/anomalies")
    parser.add_argument("--report-dir", type=str, default="output/reports")
    parser.add_argument("--contamination", type=float, default=0.02)
    args = parser.parse_args()

    run_advanced_anomaly_pipeline(args.input, args.output_dir, args.report_dir, args.contamination)

if __name__ == "__main__":
    main()
