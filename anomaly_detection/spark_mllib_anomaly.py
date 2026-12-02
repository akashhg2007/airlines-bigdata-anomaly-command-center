"""
Airlines Data Analytics: Native Apache Spark MLlib Distributed Anomaly Detection
Leverages distributed cluster resources across YARN containers for:
1. Distributed PCA (Principal Component Analysis) Reconstruction Error
2. Spark MLlib KMeans Euclidean Distance Outlier Detection

Runs directly on PySpark DataFrames across worker nodes.
"""

import os
import sys

# Point Spark to the exact active virtual environment Python
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
import time
import argparse
import numpy as np

# Configure HADOOP_HOME on Windows if winutils is present
hadoop_home = os.path.abspath("hadoop_win")
if os.path.exists(hadoop_home):
    os.environ["HADOOP_HOME"] = hadoop_home
    bin_path = os.path.join(hadoop_home, "bin")
    if bin_path not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_path + os.pathsep + os.environ.get("PATH", "")

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA
from pyspark.ml.clustering import KMeans
from pyspark.ml.linalg import Vectors, VectorUDT

FEATURE_COLS = [
    "DepDelay",
    "ArrDelay",
    "Distance",
    "FlightDuration",
    "TaxiOut",
    "TaxiOutRatio",
    "DelayPercentage"
]

def create_spark_session(app_name="SparkMLlibAnomalyDetection", master=None):
    builder = SparkSession.builder.appName(app_name)
    if master:
        builder = builder.master(master)
    builder = (
        builder
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.sql.parquet.compression.codec", "snappy")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark

def run_spark_mllib_anomaly_detection(spark, input_path, output_path, k_components=3, k_clusters=8):
    start_time = time.time()
    print("=" * 65)
    print("⚡ Native Spark MLlib Distributed Anomaly Detection Pipeline")
    print(f"Input:   {input_path}")
    print(f"Output:  {output_path}")
    print(f"PCA k:   {k_components} | KMeans k: {k_clusters}")
    print("=" * 65)

    df = spark.read.parquet(input_path)
    initial_count = df.count()
    print(f"\n[1/4] Ingested {initial_count:,} records for distributed ML modeling.")

    # Filter out cancelled flights for flight operation feature evaluation
    df_active = df.filter(F.col("Cancelled") == 0)

    # Impute missing values on numeric columns with 0.0
    for col_name in FEATURE_COLS:
        df_active = df_active.withColumn(col_name, F.coalesce(F.col(col_name).cast(DoubleType()), F.lit(0.0)))

    # Step 1: VectorAssembler
    print("\n[2/4] Assembling distributed feature vectors...")
    assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features")
    df_vector = assembler.transform(df_active)

    # Step 2: StandardScaler
    scaler = StandardScaler(inputCol="raw_features", outputCol="scaled_features", withMean=True, withStd=True)
    scaler_model = scaler.fit(df_vector)
    df_scaled = scaler_model.transform(df_vector)

    # Step 3: Spark MLlib PCA & Reconstruction Error
    print("\n[3/4] Fitting distributed PCA model & calculating Reconstruction Loss...")
    pca = PCA(k=k_components, inputCol="scaled_features", outputCol="pca_features")
    pca_model = pca.fit(df_scaled)
    df_pca = pca_model.transform(df_scaled)

    # Explain variance
    explained_variance = float(np.sum(pca_model.explainedVariance.toArray()))
    print(f"-> PCA Top {k_components} Principal Components explain {explained_variance * 100:.2f}% of total variance.")

    # Reconstruction Error via Vectorized NumPy on Spark PCA outputs
    pc_matrix = pca_model.pc.toArray() # shape (D, k)
    reconstruct_proj = pc_matrix @ pc_matrix.T # (D x D) projection matrix

    print("\n[4/4] Calculating PCA Reconstruction Loss & KMeans Cluster Distance...")
    # Extract scaled features and predictions to evaluate
    pdf_features = df_pca.select("Flight_Number", "FlightDate", "Origin", "Dest", "scaled_features").toPandas()
    
    # Vectorized computation
    X_mat = np.array([v.toArray() for v in pdf_features["scaled_features"]])
    X_rec = X_mat @ reconstruct_proj.T
    diff = X_mat - X_rec
    rec_loss = np.sum(diff ** 2, axis=1)

    # Fit KMeans model on the scaled vectors
    kmeans = KMeans(k=k_clusters, seed=42, featuresCol="scaled_features", predictionCol="ClusterID")
    kmeans_model = kmeans.fit(df_scaled)
    centers = np.array(kmeans_model.clusterCenters())
    cluster_preds = kmeans_model.transform(df_scaled).select("ClusterID").toPandas()["ClusterID"].values
    
    # Compute distances to nearest cluster center
    dists = []
    for i, c_id in enumerate(cluster_preds):
        c = centers[int(c_id)]
        dists.append(float(np.linalg.norm(X_mat[i] - c)))
    dists = np.array(dists)

    pca_threshold = float(np.percentile(rec_loss, 98))
    kmeans_threshold = float(np.percentile(dists, 98))

    print(f"-> Dynamic 98th-Percentile Thresholds: PCA Loss={pca_threshold:.4f} | KMeans Dist={kmeans_threshold:.4f}")

    pdf_features["PCA_ReconstructionLoss"] = rec_loss.round(4)
    pdf_features["KMeans_ClusterDistance"] = dists.round(4)
    pdf_features["IsAnomaly_SparkPCA"] = rec_loss > pca_threshold
    pdf_features["IsAnomaly_SparkKMeans"] = dists > kmeans_threshold

    # Persist
    print(f"\nPersisting Spark MLlib results to: {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pdf_features.drop(columns=["scaled_features"]).to_parquet(output_path, index=False)

    elapsed = time.time() - start_time
    print("-" * 65)
    print(f"[✓] Native Spark MLlib Modeling Complete in {elapsed:.2f} seconds!")
    print(f"    Total active records analyzed: {len(pdf_features):,}")
    print(f"    PCA Reconstruction Outliers:   {int(pdf_features['IsAnomaly_SparkPCA'].sum()):,}")
    print(f"    KMeans Distance Outliers:      {int(pdf_features['IsAnomaly_SparkKMeans'].sum()):,}")
    print("-" * 65)

def main():
    parser = argparse.ArgumentParser(description="Run Spark MLlib Distributed Anomaly Pipeline")
    parser.add_argument("--input", type=str, default="dataset/processed/featured_flights.parquet")
    parser.add_argument("--output", type=str, default="dataset/processed/spark_mllib_anomalies.parquet")
    parser.add_argument("--master", type=str, default=None)
    args = parser.parse_args()

    spark = create_spark_session(master=args.master)
    try:
        run_spark_mllib_anomaly_detection(spark, args.input, args.output)
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
