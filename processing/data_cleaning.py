"""
Airlines Data Analytics: PySpark Data Cleaning Pipeline
Distributed data cleaning running on Apache Spark & Hadoop YARN.

Performs:
1. Distributed schema inference & ingestion from HDFS/local
2. Composite key deduplication
3. Missing value & cancellation semantics handling
4. Type validation & outlier filtering
5. Output persistence in Parquet format
"""

import os
import sys
import time
import argparse

# Configure HADOOP_HOME on Windows if winutils is present
hadoop_home = os.path.abspath("hadoop_win")
if os.path.exists(hadoop_home):
    os.environ["HADOOP_HOME"] = hadoop_home
    bin_path = os.path.join(hadoop_home, "bin")
    if bin_path not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_path + os.pathsep + os.environ.get("PATH", "")

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType

def create_spark_session(app_name="AirlinesDataCleaning", master=None):
    """
    Initialize SparkSession. If master is not specified, it will adapt
    to SPARK_MASTER or default to local[*] or yarn.
    """
    builder = SparkSession.builder.appName(app_name)
    
    if master:
        builder = builder.master(master)
    
    # Configure performance and memory
    builder = (
        builder
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "snappy")
    )
    
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark

def clean_airline_data(spark, input_path, output_path):
    """
    Execute distributed data cleaning pipeline on airline datasets.
    """
    start_time = time.time()
    print("=" * 60)
    print(f"Starting PySpark Data Cleaning")
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print("=" * 60)

    # 1. Read Raw Dataset
    print("\n[Step 1/5] Ingesting CSV dataset...")
    df = spark.read.csv(input_path, header=True, inferSchema=True)
    raw_count = df.count()
    print(f"-> Ingested {raw_count:,} raw records with {len(df.columns)} columns.")

    # 2. Composite Key Deduplication
    print("\n[Step 2/5] Performing composite key deduplication...")
    dedup_cols = ["FlightDate", "Airline", "Flight_Number", "Origin", "CRSDepTime"]
    df_dedup = df.dropDuplicates(subset=dedup_cols)
    dedup_count = df_dedup.count()
    duplicates_removed = raw_count - dedup_count
    print(f"-> Removed {duplicates_removed:,} duplicate records. Remaining: {dedup_count:,}")

    # 3. Type Conversion & Validation
    print("\n[Step 3/5] Validating data types and business constraints...")
    numeric_cols = [
        "DepDelay", "ArrDelay", "Distance", "ActualElapsedTime",
        "CRSElapsedTime", "AirTime", "TaxiOut", "CarrierDelay",
        "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"
    ]
    for col_name in numeric_cols:
        if col_name in df_dedup.columns:
            df_dedup = df_dedup.withColumn(col_name, F.col(col_name).cast(DoubleType()))

    int_cols = ["Cancelled", "Diverted", "Flight_Number"]
    for col_name in int_cols:
        if col_name in df_dedup.columns:
            df_dedup = df_dedup.withColumn(col_name, F.col(col_name).cast(IntegerType()))

    # Constraint filter: Distance must be strictly positive (> 0)
    df_valid = df_dedup.filter((F.col("Distance") > 0) | F.col("Distance").isNull())

    # 4. Handle Missing Values with Cancellation Semantics
    print("\n[Step 4/5] Applying cancellation semantics & missing value logic...")
    # For flights that flew (Cancelled == 0), fill missing delays with 0
    # For Cancelled flights (Cancelled == 1), explicitly maintain NULL / NaN for arrival delay
    df_cleaned = df_valid.withColumn(
        "DepDelay",
        F.when(F.col("Cancelled") == 1, F.col("DepDelay"))
         .otherwise(F.coalesce(F.col("DepDelay"), F.lit(0.0)))
    ).withColumn(
        "TaxiOut",
        F.when(F.col("Cancelled") == 1, F.lit(None))
         .otherwise(F.coalesce(F.col("TaxiOut"), F.lit(15.0)))
    ).withColumn(
        "ArrDelay",
        F.when(F.col("Cancelled") == 1, F.lit(None))
         .otherwise(F.coalesce(F.col("ArrDelay"), F.col("DepDelay")))
    )

    clean_count = df_cleaned.count()
    print(f"-> Validated records after cleaning: {clean_count:,}")

    # 5. Write Cleaned Dataset (Parquet)
    print(f"\n[Step 5/5] Persisting cleaned records to: {output_path}...")
    try:
        df_cleaned.write.mode("overwrite").parquet(output_path)
    except Exception as e:
        print(f"[!] Native Spark Parquet write encountered Windows lock: {e}")
        print("[!] Using distributed toPandas -> PyArrow fallback write...")
        pdf = df_cleaned.toPandas()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        pdf.to_parquet(output_path, index=False)
    
    elapsed = time.time() - start_time
    print("-" * 60)
    print(f"[✓] Data Cleaning Completed Successfully in {elapsed:.2f} seconds!")
    print(f"    Raw records:         {raw_count:,}")
    print(f"    Cleaned records:     {clean_count:,}")
    print(f"    Throughput:          {clean_count / max(0.01, elapsed):,.1f} records/sec")
    print("-" * 60)
    return clean_count

def main():
    parser = argparse.ArgumentParser(description="Airlines PySpark Data Cleaning Pipeline")
    parser.add_argument("--input", type=str, default="dataset/raw/flights_2026.csv", help="Input file (HDFS or local)")
    parser.add_argument("--output", type=str, default="dataset/processed/cleaned_flights.parquet", help="Output Parquet path")
    parser.add_argument("--master", type=str, default=None, help="Spark master URL (e.g. yarn, local[*])")
    args = parser.parse_args()

    spark = create_spark_session(master=args.master)
    try:
        clean_airline_data(spark, args.input, args.output)
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
