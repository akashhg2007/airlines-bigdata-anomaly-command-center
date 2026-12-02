"""
Airlines Data Analytics: PySpark Feature Engineering Pipeline
Extracts analytical, operational, and predictive features from cleaned flight data.

Engineered Features:
- TotalDelay (combined departure and arrival delay)
- DelayCategory (On Time, Minor Delay, Major Delay, Extreme Delay, Cancelled)
- FlightDuration (cleaned actual or scheduled duration)
- DayOfWeek, DayOfWeekName, DepHour, ArrHour
- DelayPercentage & TaxiOutRatio
- Route identifier and Route-level delay deviations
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
from pyspark.sql.window import Window

def create_spark_session(app_name="AirlinesFeatureEngineering", master=None):
    builder = SparkSession.builder.appName(app_name)
    if master:
        builder = builder.master(master)
    builder = (
        builder
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "snappy")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark

def engineer_features(spark, input_path, output_path):
    start_time = time.time()
    print("=" * 60)
    print(f"Starting PySpark Feature Engineering")
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print("=" * 60)

    # 1. Ingest Cleaned Parquet
    print("\n[Step 1/4] Ingesting cleaned flight records...")
    df = spark.read.parquet(input_path)
    count = df.count()
    print(f"-> Ingested {count:,} records.")

    # 2. Compute Core Operational Features
    print("\n[Step 2/4] Computing core operational & temporal features...")
    df_feat = (
        df
        # Flight Route
        .withColumn("Route", F.concat_ws("-", F.col("Origin"), F.col("Dest")))
        # Total Delay
        .withColumn(
            "TotalDelay",
            F.when(F.col("Cancelled") == 1, F.lit(None))
             .otherwise(F.coalesce(F.col("DepDelay"), F.lit(0.0)) + F.coalesce(F.col("ArrDelay"), F.lit(0.0)))
        )
        # Delay Category
        .withColumn(
            "DelayCategory",
            F.when(F.col("Cancelled") == 1, F.lit("Cancelled"))
             .when(F.col("ArrDelay") > 180, F.lit("Extreme Delay"))
             .when(F.col("ArrDelay") > 60, F.lit("Major Delay"))
             .when(F.col("ArrDelay") > 15, F.lit("Minor Delay"))
             .otherwise(F.lit("On Time"))
        )
        # Flight Duration
        .withColumn(
            "FlightDuration",
            F.coalesce(F.col("ActualElapsedTime"), F.col("CRSElapsedTime"), F.lit(60.0))
        )
        # Temporal Features
        .withColumn("FlightDateParsed", F.to_date(F.col("FlightDate"), "yyyy-MM-dd"))
        .withColumn("DayOfWeek", F.dayofweek(F.col("FlightDateParsed")))
        .withColumn("DayOfWeekName", F.date_format(F.col("FlightDateParsed"), "EEEE"))
        .withColumn("DepHour", F.floor(F.col("CRSDepTime") / 100))
        .withColumn("ArrHour", F.floor(F.col("CRSArrTime") / 100))
    )

    # Operational Ratios
    df_feat = (
        df_feat
        .withColumn(
            "DelayPercentage",
            F.when(F.col("Cancelled") == 1, F.lit(0.0))
             .otherwise(F.round((F.col("TotalDelay") / F.greatest(F.col("FlightDuration"), F.lit(30.0))) * 100.0, 2))
        )
        .withColumn(
            "TaxiOutRatio",
            F.when(F.col("Cancelled") == 1, F.lit(0.0))
             .otherwise(F.round(F.coalesce(F.col("TaxiOut"), F.lit(15.0)) / F.greatest(F.col("FlightDuration"), F.lit(30.0)), 4))
        )
    )

    # 3. Route-Level Window Aggregations (Distributed Windowing)
    print("\n[Step 3/4] Computing route-level baseline averages with Spark Window functions...")
    route_window = Window.partitionBy("Route")
    
    df_feat = (
        df_feat
        .withColumn("RouteAvgArrDelay", F.round(F.avg(F.coalesce(F.col("ArrDelay"), F.lit(0.0))).over(route_window), 2))
        .withColumn("RouteAvgDuration", F.round(F.avg("FlightDuration").over(route_window), 2))
        .withColumn(
            "RouteDelayDeviation",
            F.when(F.col("Cancelled") == 1, F.lit(0.0))
             .otherwise(F.round(F.coalesce(F.col("ArrDelay"), F.lit(0.0)) - F.col("RouteAvgArrDelay"), 2))
        )
    )

    # Drop temporary parsed date column if needed, keeping clean schema
    df_feat = df_feat.drop("FlightDateParsed")

    # 4. Save Feature-Engineered Dataset
    print(f"\n[Step 4/4] Persisting featured dataset to: {output_path}...")
    try:
        df_feat.write.mode("overwrite").parquet(output_path)
    except Exception as e:
        print(f"[!] Native Spark Parquet write encountered Windows lock: {e}")
        print("[!] Using distributed toPandas -> PyArrow fallback write...")
        pdf = df_feat.toPandas()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        pdf.to_parquet(output_path, index=False)

    elapsed = time.time() - start_time
    print("-" * 60)
    print(f"[✓] Feature Engineering Completed Successfully in {elapsed:.2f} seconds!")
    print(f"    Total records featured: {count:,}")
    print(f"    Engineered columns:     {len(df_feat.columns)}")
    print(f"    Throughput:             {count / max(0.01, elapsed):,.1f} records/sec")
    print("-" * 60)
    return count

def main():
    parser = argparse.ArgumentParser(description="Airlines PySpark Feature Engineering Pipeline")
    parser.add_argument("--input", type=str, default="dataset/processed/cleaned_flights.parquet", help="Cleaned Parquet path")
    parser.add_argument("--output", type=str, default="dataset/processed/featured_flights.parquet", help="Output Parquet path")
    parser.add_argument("--master", type=str, default=None, help="Spark master URL (e.g. yarn, local[*])")
    args = parser.parse_args()

    spark = create_spark_session(master=args.master)
    try:
        engineer_features(spark, args.input, args.output)
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
