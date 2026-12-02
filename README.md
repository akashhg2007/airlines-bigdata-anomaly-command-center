# Airlines Big Data Analytics: Enterprise Anomaly Command Center

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Apache Hadoop](https://img.shields.io/badge/Apache_Hadoop-3.3.6-66CCFF?logo=apachehadoop&logoColor=black)](https://hadoop.apache.org/)
[![Apache Spark](https://img.shields.io/badge/Apache_Spark-3.5-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-FF6F00?logo=scikitlearn&logoColor=white)](https://shap.readthedocs.io/)
[![PyDeck](https://img.shields.io/badge/PyDeck-3D_Geospatial-00D2B4?logo=uber&logoColor=white)](https://deckgl.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Command_Center-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

An end-to-end distributed Big Data Analytics and Operational Intelligence platform for detecting, explaining, and quantifying flight operational anomalies and cascading rotational delays using **Apache Hadoop (HDFS & YARN)**, **Apache Spark 3.5 & MLlib**, **Multi-Engine Ensemble ML**, **SHAP Explainable AI**, **NetworkX Graph Analytics**, **FAA Aviation Economics**, and a **7-Tab PyDeck 3D Streamlit Command Center**.

---

## Table of Contents
- [Architecture Overview](#architecture-overview)
- [Quick Start](#quick-start)
- [Dockerized Hadoop & YARN Cluster](#dockerized-hadoop--yarn-cluster)
- [7-Stage End-to-End Pipeline](#7-stage-end-to-end-pipeline)
- [7-Tab Enterprise Command Center](#7-tab-enterprise-command-center)
- [Model Evaluation & Empirical Benchmarks](#model-evaluation--empirical-benchmarks)
- [Repository Structure](#repository-structure)
- [Testing & Documentation](#testing--documentation)

---

## Architecture Overview

```text
┌──────────────────────────────────┐
│ Layer 1: Ingestion & Streaming   │ ──► BTS On-Time Generator (50K records) + ADS-B Micro-Batch Stream
└────────────────┬─────────────────┘
                 │
┌────────────────▼─────────────────┐
│ Layer 2: Storage & Schemas       │ ──► HDFS (NameNode :9870, DataNode :9864) + Snappy Parquet
└────────────────┬─────────────────┘
                 │
┌────────────────▼─────────────────┐
│ Layer 3: Resource Scheduling     │ ──► Hadoop YARN (ResourceManager :8088, NodeManager :8042)
└────────────────┬─────────────────┘
                 │
┌────────────────▼─────────────────┐
│ Layer 4: Distributed Compute     │ ──► Apache Spark 3.5 (Dedup & Window Route Baselines @ 10.5K rec/s)
└────────────────┬─────────────────┘
                 │
┌────────────────▼─────────────────┐
│ Layer 5: MLlib, Ensemble & XAI   │ ──► Spark MLlib PCA (k=3) + KMeans (k=8)
│                                  │ ──► Isolation Forest + Z-Score (|Z|>3) + 4 Business Rules
│                                  │ ──► SHAP TreeExplainer Global & Per-Flight Root Causes
└────────────────┬─────────────────┘
                 │
┌────────────────▼─────────────────┐
│ Layer 6: Economics & Graphs      │ ──► FAA Delay Cost ($148.72/min) + NetworkX Rotational DiGraph
└────────────────┬─────────────────┘
                 │
┌────────────────▼─────────────────┐
│ Layer 7: Command Center          │ ──► 7-Tab Streamlit Dashboard + WebGL PyDeck 3D US Flight Radar
└──────────────────────────────────┘
```

---

## Quick Start

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/akashhg2007/airlines-bigdata-anomaly-command-center.git
cd airlines-bigdata-anomaly-command-center

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Full 7-Stage Pipeline
```bash
python run_pipeline.py
```
> **Note:** On Windows, `processing/` and `anomaly_detection/` automatically configure `HADOOP_HOME` using the included `hadoop_win/` binaries (`winutils.exe` and `hadoop.dll`).

### 3. Launch the Interactive Command Center
```bash
streamlit run dashboard/app.py
```
Open **http://localhost:8501** in your browser.

---

## Dockerized Hadoop & YARN Cluster

Spin up a 4-container `apache/hadoop:3.3.6` cluster (HDFS NameNode, DataNode, YARN ResourceManager, and NodeManager):

```bash
docker compose -f docker/docker-compose.yml up -d
python ingestion/upload_to_hdfs.py --file dataset/raw/flights_2026.csv --hdfs-dir /airlines/raw
```

| Service | Container | Port(s) | Configured Resources |
|---|---|---|---|
| **HDFS NameNode** | `hadoop-namenode` | `9870` (Web UI), `9000` (FS) | `/hadoop/dfs/name` |
| **HDFS DataNode** | `hadoop-datanode` | `9864` (Web UI) | `/hadoop/dfs/data`, replication `1` |
| **YARN ResourceManager** | `hadoop-resourcemanager` | `8088` (Web UI), `8032` (RPC) | `512`–`4,096 MB` per container |
| **YARN NodeManager** | `hadoop-nodemanager` | `8042` (Web UI) | `8,192 MB` RAM, `4` vCores |

---

## 7-Stage End-to-End Pipeline

1. **Dataset Simulation & Ingestion (`ingestion/generate_dataset.py`):** Generates `50,000` BTS-compliant flight records (`29` columns) across `7` US carriers (`AA`, `DL`, `UA`, `WN`, `B6`, `AS`, `NK`) and `10` major hub airports (`90` directed routes), seeding `1,050` ground-truth operational anomalies (`ANOMALY_AIR_DETOUR`, `ANOMALY_EXTREME_DELAY`, `ANOMALY_TAXI_OUT`).
2. **PySpark Distributed Cleaning (`processing/data_cleaning.py`):** Composite-key deduplication (`FlightDate`, `Airline`, `Flight_Number`, `Origin`, `CRSDepTime`) removes duplicates (`50,000` → `49,997`), validates positive `Distance > 0`, and preserves `NULL`/`NaN` on cancelled flights (`Cancelled == 1`) instead of imputing zero delay.
3. **PySpark Window Feature Engineering (`processing/feature_engineering.py`):** Expands schema from `29` to `42` columns (`Route`, `TotalDelay`, `DelayCategory`, `FlightDuration`, `DayOfWeek`, `DepHour`, `DelayPercentage`, `TaxiOutRatio`) and computes route-level baselines via `Window.partitionBy("Route")`.
4. **Native Spark MLlib Engine (`anomaly_detection/spark_mllib_anomaly.py`):** Applies `VectorAssembler` + `StandardScaler` over `49,290` active flights across `7` telemetry features:
   - **Distributed PCA (`k=3`):** Captures **92.57%** variance; flags `984` structural outliers above the 98th-percentile squared reconstruction loss.
   - **Distributed KMeans (`k=8`):** Flags `986` outliers exceeding the 98th-percentile Euclidean centroid distance.
5. **Multi-Engine Detection, SHAP XAI & Economics (`anomaly_detection/pipeline.py`):**
   - **Isolation Forest** (`n_estimators=100`, `contamination=0.02`): `986` flagged (`1.97%`)
   - **Statistical Z-Score** (`|Z| > 3.0` on `ArrDelay`): `860` flagged (`1.72%`)
   - **Aviation Business Rules** (`ArrDelay > 180m`, `TaxiOut > 60m`, `ActualElapsedTime > 1.8x CRS`, `>15%` daily origin cancellation spike): `1,049` flagged (`2.10%`)
   - **SHAP `TreeExplainer` (`anomaly_detection/xai_explainer.py`):** Computes per-flight `XAI_PrimaryDriver` and `XAI_SecondaryDriver` attributions.
   - **FAA Economics & NetworkX Graph (`analytics/cascading_delay_analyzer.py`):** Models `$148.72/min` (`$101.42` direct airline + `$47.30` passenger time) and tracks same-day `Tail_Number` rotational ripples (`118` cascading linkages).
6. **Real-Time ADS-B Stream Simulator (`streaming/flight_stream_simulator.py`):** Produces 50-packet radar micro-batches (`streaming/live_stream_state.json`) and severity-tagged alerts (`streaming/live_alerts.json`).
7. **Scalability Benchmarking (`benchmarks/scalability_benchmark.py`):** Benchmarks end-to-end compute and throughput across `25,000` to `200,000` records.

---

## 7-Tab Enterprise Command Center

- **Tab 1 — Executive & Financials:** Network loss KPIs (`$120.70M`), anomaly loss share (`$39.88M` / `33.0%`), carrier liability stacked bar chart, and Pareto donut.
- **Tab 2 — 3D Geospatial Radar:** WebGL PyDeck `ArcLayer` visualizing continental US flight trajectories (emerald normal vs. coral anomaly arcs).
- **Tab 3 — Explainable AI (SHAP):** Global Shapley feature importance ranking and individual flight telemetry drill-downs.
- **Tab 4 — Cascading Delay Graph:** "Patient Zero" tail-number leaderboard (e.g., `N995WN` `$55,770.00` cascading damage; `N949AS` `$54,134.08` flight loss + `$29,149.12` downstream ripple) and ripple distribution.
- **Tab 5 — YARN Cluster Diagnostics:** ResourceManager (`:8088`), `8,192 MB` RAM / `4` vCores telemetry, and cluster execution Gantt timeline.
- **Tab 6 — Live Stream Telemetry:** Interactive 50-packet radar ingestion trigger and live critical/high alert ticker.
- **Tab 7 — Scalability & Amdahl:** Linear `O(N)` scaling curves and sustained throughput metrics.

---

## Model Evaluation & Empirical Benchmarks

### Classification & Economic Metrics (`49,997` Analyzed Flights)

| Metric / Output | Verified Value | Details |
|---|---|---|
| **Recall** | **100.00%** | Caught all `1,050` seeded operational anomalies (`FN = 0`) |
| **Precision** | **82.87%** | `TP = 1,050`, `FP = 217`, `TN = 48,730` |
| **F1-Score** | **90.63%** | Balanced ensemble precision & recall (`1,267` total flagged; `1,015` multi-engine consensus) |
| **Accuracy** | **99.57%** | System-wide classification accuracy (`12.49s` pipeline runtime) |
| **SHAP Top Drivers** | `ArrDelay` (`25.53%`), `DelayPercentage` (`19.42%`), `DepDelay` (`15.52%`) | Followed by `TaxiOut` (`14.79%`), `TaxiOutRatio` (`13.35%`), `FlightDuration` (`7.52%`), `Distance` (`3.87%`) |
| **Total Network Loss** | **$120,698,772.48** | FAA standard `$148.72/min` cost across all delays |
| **Anomaly Loss Share** | **$39,883,580.88 (33.0%)** | `2.53%` of flights account for 33% of network delay costs |
| **Cascading Linkages** | **118 Edges ($756,984.80)** | Downstream reactionary delays across shared aircraft tail numbers |

### Empirical Scalability (`25,000` to `200,000` Records)

| Dataset Size | Cleaning & Transform (s) | Anomaly Detection (s) | Total Compute (s) | Throughput (rec/sec) | Memory (MB) |
|---|---|---|---|---|---|
| `25,000` | `0.01` | `1.80` | `1.81` | `13,839.4` | `8.08` |
| `50,000` | `0.02` | `3.34` | `3.35` | `14,914.1` | `17.61` |
| `100,000` | `0.03` | `6.70` | `6.73` | `14,855.9` | `35.21` |
| `200,000` | `0.06` | `13.35` | `13.41` | `14,915.7` | `70.42` |

![Scalability Curve](output/reports/scalability_curve.png)

---

## Repository Structure

```text
├── analytics/
│   └── cascading_delay_analyzer.py      # FAA delay cost model & NetworkX tail-number propagation
├── anomaly_detection/
│   ├── business_rules.py                # 4 aviation domain heuristics
│   ├── isolation_forest.py              # Multivariate Isolation Forest detector
│   ├── pipeline.py                      # Unified ensemble + SHAP + economics + geo enrichment
│   ├── spark_mllib_anomaly.py           # Distributed Spark MLlib PCA & KMeans outliers
│   ├── xai_explainer.py                 # SHAP TreeExplainer attribution engine
│   └── zscore.py                        # Statistical |Z| > 3.0 detector
├── benchmarks/
│   └── scalability_benchmark.py         # 25k–200k throughput & memory scaling suite
├── dashboard/
│   └── app.py                           # 7-tab Glassmorphic Streamlit + PyDeck 3D UI
├── dataset/
│   ├── raw/                             # BTS-schema flights CSV
│   └── processed/                       # Cleaned, featured & Spark MLlib Parquet outputs
├── docker/
│   ├── docker-compose.yml               # 4-container Apache Hadoop 3.3.6 cluster
│   └── hadoop.env                       # Cluster environment configuration
├── docs/
│   └── seminar_explanation.md           # Elevator pitch & viva Q&A guide
├── hadoop/configuration/                # core-site.xml, hdfs-site.xml, mapred-site.xml, yarn-site.xml
├── hadoop_win/bin/                      # Windows Spark/Hadoop winutils.exe & hadoop.dll
├── ingestion/
│   ├── generate_dataset.py              # BTS flight dataset & anomaly simulator
│   └── upload_to_hdfs.py                # CLI / Docker HDFS ingestion script
├── output/
│   ├── anomalies/                       # Final Parquet, detected CSV & Patient Zero leaderboard
│   └── reports/                         # Evaluation JSON, markdown summary & scalability curve
├── processing/
│   ├── data_cleaning.py                 # PySpark dedup & cancellation-preserving cleaning
│   └── feature_engineering.py           # PySpark windowing & operational ratio features
├── streaming/
│   └── flight_stream_simulator.py       # Real-time ADS-B micro-batch radar simulator
├── tests/                               # PyTest suite (7 unit & integration tests)
├── Airlines_Big_Data_Analytics_Presentation.pptx  # 14-slide project presentation deck
├── plan.md                              # Original project architecture & planning blueprint
├── requirements.txt                     # Python dependencies
└── run_pipeline.py                      # Master end-to-end 7-stage pipeline runner
```

---

## Testing & Documentation

Run the automated test suite (`7/7` tests passing):
```bash
pytest tests/ -v
```
- **Tests Covered:** Z-score, Isolation Forest, and business rules (`tests/test_anomaly.py`), composite-key deduplication & cancellation `NaN` invariants (`tests/test_cleaning.py`), and dashboard output/KPI integrity (`tests/test_dashboard.py`).
- **Presentation & Viva Resources:**
  - Slide deck: `Airlines_Big_Data_Analytics_Presentation.pptx`
  - Viva defense script & Q&A: [docs/seminar_explanation.md](docs/seminar_explanation.md)
