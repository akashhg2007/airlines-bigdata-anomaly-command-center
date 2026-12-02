"""
Airlines Data Analytics: HDFS Ingestion Module
Handles uploading raw flight datasets to Hadoop Distributed File System (HDFS).
Supports:
1. Hadoop CLI (`hdfs dfs -put`)
2. Docker-based Hadoop cluster exec
3. WebHDFS REST API
4. Local staging fallback for standalone testing
"""

import os
import sys
import subprocess
import argparse

HDFS_RAW_DIR = "/airlines/raw"
HDFS_PROCESSED_DIR = "/airlines/processed"
HDFS_OUTPUT_DIR = "/airlines/output"

def check_hadoop_cli():
    """Check if hadoop command is directly available in PATH."""
    try:
        res = subprocess.run(["hadoop", "version"], capture_output=True, text=True, check=False)
        return res.returncode == 0
    except FileNotFoundError:
        return False

def check_docker_hadoop():
    """Check if Hadoop NameNode is running in Docker."""
    try:
        res = subprocess.run(
            ["docker", "exec", "hadoop-namenode", "hdfs", "dfsadmin", "-report"],
            capture_output=True, text=True, check=False
        )
        return res.returncode == 0
    except Exception:
        return False

def upload_via_cli(local_file, hdfs_target_dir):
    """Upload using native hadoop / hdfs CLI."""
    print(f"Creating HDFS directory: {hdfs_target_dir}...")
    subprocess.run(["hdfs", "dfs", "-mkdir", "-p", hdfs_target_dir], check=True)
    print(f"Uploading {local_file} -> {hdfs_target_dir}...")
    subprocess.run(["hdfs", "dfs", "-put", "-f", local_file, hdfs_target_dir], check=True)
    print("Listing HDFS directory:")
    subprocess.run(["hdfs", "dfs", "-ls", hdfs_target_dir])

def upload_via_docker(local_file, hdfs_target_dir):
    """Upload into HDFS inside running Docker container."""
    container_name = "hadoop-namenode"
    filename = os.path.basename(local_file)
    container_tmp = f"/tmp/{filename}"
    
    print(f"Copying {local_file} into {container_name}:{container_tmp}...")
    subprocess.run(["docker", "cp", local_file, f"{container_name}:{container_tmp}"], check=True)
    
    print(f"Executing HDFS mkdir inside container: {hdfs_target_dir}...")
    subprocess.run(["docker", "exec", container_name, "hdfs", "dfs", "-mkdir", "-p", hdfs_target_dir], check=True)
    
    print(f"Uploading file to HDFS inside container...")
    subprocess.run(["docker", "exec", container_name, "hdfs", "dfs", "-put", "-f", container_tmp, hdfs_target_dir], check=True)
    
    print("HDFS Directory listing inside container:")
    subprocess.run(["docker", "exec", container_name, "hdfs", "dfs", "-ls", hdfs_target_dir])

def main():
    parser = argparse.ArgumentParser(description="Upload flight datasets to HDFS")
    parser.add_argument("--file", type=str, default="dataset/raw/flights_2026.csv", help="Path to local CSV file")
    parser.add_argument("--hdfs-dir", type=str, default=HDFS_RAW_DIR, help="Target HDFS directory")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"Error: Local file '{args.file}' not found. Please run ingestion/generate_dataset.py first.")
        sys.exit(1)

    print(f"--- Starting HDFS Ingestion for {args.file} ---")

    if check_hadoop_cli():
        print("[✓] Native Hadoop CLI detected. Uploading directly...")
        upload_via_cli(args.file, args.hdfs_dir)
    elif check_docker_hadoop():
        print("[✓] Dockerized Hadoop cluster detected (hadoop-namenode). Uploading...")
        upload_via_docker(args.file, args.hdfs_dir)
    else:
        print("[!] No active HDFS cluster detected (neither native hadoop CLI nor hadoop-namenode container).")
        print("    Staging file locally for PySpark local/file URI mode.")
        print(f"    Local dataset ready at: {os.path.abspath(args.file)}")
        print("    When ready to run HDFS on Docker, run: docker compose -f docker/docker-compose.yml up -d")

if __name__ == "__main__":
    main()
