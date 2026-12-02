a# Airlines Data Analytics: A YARN Approach to Anomaly Detection

## 📋 Project Plan

> **IMPORTANT:** This document is the **master project plan**. All implementation work should follow this blueprint phase by phase. No code should be written until the corresponding phase is fully understood.

---

## 1. Project Overview

| Field | Detail |
|---|---|
| **Project Title** | Airlines Data Analytics: A YARN Approach to Anomaly Detection |
| **Domain** | Big Data Analytics / Machine Learning |
| **Category** | College Major Project |
| **Date Created** | 2026-11-17 |
| **Status** | 📝 Planning |

### 1.1 Problem Statement

The airline industry generates massive volumes of operational data daily — thousands of flights producing records on departure times, arrival times, delays, cancellations, distances, and more. Manually identifying unusual patterns (e.g., a flight delayed 320 minutes when the norm is 10–30 minutes) across millions of records is impractical. Traditional single-machine analysis systems struggle with the scale and speed required.

### 1.2 Proposed Solution

Build a **scalable data analytics system** using Hadoop YARN for distributed resource management that:

1. Collects and stores large airline datasets in HDFS.
2. Processes millions of flight records using Apache Spark (running on YARN).
3. Detects anomalous flight delays, cancellations, and operational patterns using Isolation Forest, Z-score, and business rules.
4. Presents results through an interactive Streamlit dashboard.

### 1.3 Core Objectives

| # | Objective |
|---|---|
| 1 | Collect and store large airline datasets (BTS On-Time Performance) |
| 2 | Process millions of flight records in a distributed manner |
| 3 | Identify unusual flight delay and cancellation patterns |
| 4 | Detect abnormal operational trends using ML (Isolation Forest) |
| 5 | Analyse airline and airport performance |
| 6 | Generate visual reports and an interactive analytics dashboard |
| 7 | Demonstrate Hadoop YARN managing Spark processing jobs |

---

## 2. Project Architecture

### 2.1 Six-Layer Architecture

```
Layer 1: Data Collection  ──►  BTS CSV Datasets
         │
Layer 2: Data Storage     ──►  HDFS (NameNode + DataNodes)
         │
Layer 3: Resource Mgmt    ──►  YARN (ResourceManager + NodeManager)
         │
Layer 4: Data Processing   ──►  Apache Spark / PySpark
         │
Layer 5: Anomaly Detection ──►  Isolation Forest + Z-Score + Rules
         │
Layer 6: Visualization     ──►  Streamlit Dashboard
```

### 2.2 End-to-End Data Flow

```
Collect → Store → Manage → Process → Detect → Analyse → Visualize
```

```
1. Airline Dataset  →  2. HDFS Storage  →  3. YARN (Resource Mgmt)
        (CSV)           (Distributed)       (RM + NM + AM)
                                                  │
4. Spark Processing  ←──────────────────────────────
   (Clean & Transform)
        │
5. Anomaly Detection  →  6. Results (Normal + Flagged)  →  7. Dashboard
   (IF + Z-Score)                                          (Charts & Alerts)
```

### 2.3 Layer Details

#### Layer 1 — Data Collection
- **Source:** U.S. Bureau of Transportation Statistics (BTS) — Airline On-Time Performance Dataset
- **Format:** CSV files
- **Key Fields:**

| Field | Description |
|---|---|
| `FlightDate` | Date of flight |
| `Airline` | Airline company code |
| `Flight_Number` | Unique flight identifier |
| `Origin` | Departure airport code |
| `Dest` | Arrival airport code |
| `DepDelay` | Departure delay (minutes) |
| `ArrDelay` | Arrival delay (minutes) |
| `Distance` | Flight distance (miles) |
| `ActualElapsedTime` | Actual flight duration (minutes) |
| `Cancelled` | Cancellation status (0/1) |
| `Diverted` | Diversion status (0/1) |
| `WeatherDelay` | Weather-related delay (minutes) |
| `CarrierDelay` | Airline-related delay (minutes) |
| `TaxiOut` | Taxi-out time (minutes) |

#### Layer 2 — Data Storage (HDFS)
- **Components:** NameNode (metadata) + DataNodes (data blocks)
- **HDFS Directory Structure:**

```
/airlines/
├── raw/                      ← Original CSV uploads
│   ├── flights_2024.csv
│   ├── flights_2025.csv
│   └── flights_2026.csv
├── processed/
│   ├── cleaned_flights/      ← After dedup, missing value handling
│   └── transformed_flights/  ← After feature engineering
└── output/
    ├── anomalies/            ← Detected anomaly records (Parquet)
    ├── reports/              ← Summary statistics
    └── statistics/           ← Aggregated metrics
```

#### Layer 3 — Resource Management (YARN)
- **Purpose:** Distribute processing tasks across available machines (or containers in pseudo-distributed mode)

| Component | Responsibility |
|---|---|
| ResourceManager | Allocates CPU and memory for jobs |
| NodeManager | Manages individual worker nodes |
| ApplicationMaster | Coordinates each Spark job |
| Containers | Execute data-processing tasks |

- **Key point:** YARN does NOT detect anomalies. It manages the computing resources used by Spark.
- **Job flow:** User submits job → ResourceManager allocates → ApplicationMaster coordinates → NodeManagers execute → Results to HDFS → Resources released.

#### Layer 4 — Data Preprocessing (Spark/PySpark)
- **Step 1:** Remove duplicate records (using flight identifier composite key)
- **Step 2:** Handle missing values (cancelled flights get `NaN` for ArrDelay — do NOT replace with 0)
- **Step 3:** Convert data types (dates, numerics, categoricals)
- **Step 4:** Feature engineering:

| New Feature | Derivation |
|---|---|
| `TotalDelay` | `DepDelay + ArrDelay` (with NaN handling) |
| `DelayCategory` | "Delayed" if ArrDelay > 15, else "On Time" |
| `FlightDuration` | `ActualElapsedTime` (cleaned) |
| `DayOfWeek` | Extracted from `FlightDate` |
| `DepHour` | Hour extracted from departure time |
| `DelayPercentage` | `TotalDelay / ActualElapsedTime × 100` |

#### Layer 5 — Anomaly Detection (Three Approaches)

| Method | Type | Role | How It Works |
|---|---|---|---|
| **Isolation Forest** | ML (Primary) | Main detector | Randomly splits data; anomalies isolated with fewer splits |
| **Z-Score** | Statistical (Supporting) | Univariate check | Flags records where |Z| > 3 (delay far from mean) |
| **Business Rules** | Rule-based (Supporting) | Domain logic | Flags delay > 180 min, abnormal cancellation spikes, etc. |

- **Isolation Forest features:** `DepDelay`, `ArrDelay`, `Distance`, `ActualElapsedTime`, `TaxiOut`
- **Contamination parameter:** `0.02` (assumed 2% anomaly rate — tunable)
- **Z-Score formula:** Z = (x - μ) / σ, flag if |Z| > 3

#### Layer 6 — Visualization (Streamlit Dashboard)

| Dashboard Section | Content |
|---|---|
| **Overview** | Total flights, normal flights, anomalous flights, cancelled flights |
| **Delay Analysis** | Avg delay per airline, airport-wise delay, monthly trends |
| **Anomaly Details** | Flight #, airline, origin, dest, delay, anomaly score, reason |
| **Reports** | Downloadable anomaly reports with statistical characteristics |

- **Filters:** Airline, Airport, Date range, Flight number, Delay category

---

## 3. Technology Stack

```
┌──────────────────────────────────────────────────────┐
│              INFRASTRUCTURE LAYER                     │
│  Apache Hadoop 3.x  │  HDFS  │  YARN                │
├──────────────────────────────────────────────────────┤
│              PROCESSING LAYER                         │
│  Apache Spark 3.x   │  PySpark                       │
├──────────────────────────────────────────────────────┤
│           ML & ANALYTICS LAYER                        │
│  Python 3.x  │  Scikit-learn  │  Pandas  │  NumPy    │
├──────────────────────────────────────────────────────┤
│            VISUALIZATION LAYER                        │
│  Streamlit   │  Plotly / Matplotlib                   │
└──────────────────────────────────────────────────────┘
```

| Technology | Version | Purpose |
|---|---|---|
| Java (JDK) | 8 or 11 | Hadoop/Spark runtime |
| Apache Hadoop | 3.x | Big data ecosystem (HDFS + YARN) |
| Apache Spark | 3.x (compatible) | Distributed data processing |
| Python | 3.8+ | Data analysis and ML scripting |
| PySpark | (bundled with Spark) | Python interface for Spark |
| Scikit-learn | Latest stable | Isolation Forest implementation |
| Pandas | Latest stable | Data exploration and cleaning |
| NumPy / SciPy | Latest stable | Statistical computations (Z-Score) |
| Streamlit | Latest stable | Interactive analytics dashboard |
| Plotly / Matplotlib | Latest stable | Charts and visualizations |

> **CRITICAL TECHNICAL DECISION:** Run Spark in **YARN mode** (`--master yarn`) so processing jobs use YARN-managed cluster resources. This is what makes the project a genuine Big Data project rather than just a Python script.

---

## 4. Project Modules

| Module | Name | Deliverable | Layer |
|---|---|---|---|
| M1 | Data Collection | Downloaded BTS CSV datasets | L1 |
| M2 | Data Ingestion | CSV files uploaded to HDFS | L2 |
| M3 | Resource Management | Hadoop + YARN configured and running | L3 |
| M4 | Data Preprocessing | Cleaned, deduplicated, type-converted data | L4 |
| M5 | Feature Extraction | Selected and scaled features for ML | L4/L5 |
| M6 | Anomaly Detection | Isolation Forest + Z-Score + Rules applied | L5 |
| M7 | Result Storage | Anomaly results saved to HDFS (Parquet) | L5/L6 |
| M8 | Dashboard | Streamlit app displaying analytics + anomalies | L6 |

---

## 5. Development Phases

### Phase 1 — Environment Setup
> **Goal:** Get Hadoop, HDFS, YARN, and Spark running in pseudo-distributed mode.

| # | Task | Details | Verification |
|---|---|---|---|
| 1.1 | Install Java JDK | JDK 8 or 11 | `java -version` |
| 1.2 | Install Hadoop 3.x | Download, extract, set env vars | `hadoop version` |
| 1.3 | Configure HDFS | Edit `core-site.xml`, `hdfs-site.xml` | `hdfs dfs -ls /` succeeds |
| 1.4 | Configure YARN | Edit `yarn-site.xml`, `mapred-site.xml` | `yarn node -list` shows node |
| 1.5 | Start services | `start-dfs.sh`, `start-yarn.sh` | NameNode UI on :9870, RM UI on :8088 |
| 1.6 | Install Spark + PySpark | Download Spark, set `SPARK_HOME` | `spark-submit --version` |
| 1.7 | Verify Spark-on-YARN | Submit a sample job with `--master yarn` | Job visible in YARN RM UI |
| 1.8 | Install Python packages | `pip install pandas scikit-learn streamlit plotly` | Import succeeds |

> **⚠️ OS NOTE:** Hadoop runs natively on Linux. On Windows, use **WSL2 (Ubuntu)** or a Linux VM. The recommended OS is Ubuntu Linux.

### Phase 2 — Dataset Preparation
> **Goal:** Acquire, ingest, explore, and clean the airline dataset.

| # | Task | Details |
|---|---|---|
| 2.1 | Download BTS data | Start with **1 month** of data for testing |
| 2.2 | Inspect locally | Check columns, row count, file size |
| 2.3 | Create HDFS directories | `hdfs dfs -mkdir -p /airlines/raw` |
| 2.4 | Upload to HDFS | `hdfs dfs -put flights.csv /airlines/raw/` |
| 2.5 | Load in PySpark | `spark.read.csv("hdfs:///airlines/raw/", header=True, inferSchema=True)` |
| 2.6 | Exploratory Data Analysis | Schema, row count, null counts, delay distribution, top airlines |
| 2.7 | Data cleaning | Remove duplicates, handle NaNs, fix data types |
| 2.8 | Feature engineering | Create `TotalDelay`, `DelayCategory`, `DayOfWeek`, `DepHour`, etc. |
| 2.9 | Save processed data | Write cleaned DataFrame to `hdfs:///airlines/processed/` as Parquet |
| 2.10 | Scale up | After pipeline works, add more months/years of data |

### Phase 3 — Anomaly Detection
> **Goal:** Implement and compare three anomaly detection methods.

| # | Task | Details |
|---|---|---|
| 3.1 | Feature selection | Select `DepDelay`, `ArrDelay`, `Distance`, `ActualElapsedTime`, `TaxiOut` |
| 3.2 | Feature scaling | StandardScaler on numeric features |
| 3.3 | Z-Score detection | Calculate Z-scores, flag |Z| > 3 on `ArrDelay` |
| 3.4 | Isolation Forest | Train with `contamination=0.02`, predict anomalies |
| 3.5 | Business rules | Flag delay > 180 min, abnormal cancellation rates per airport |
| 3.6 | Combine results | Merge flags from all three methods; label each anomaly's detection source |
| 3.7 | Compare methods | Count anomalies per method, overlap analysis |
| 3.8 | Generate anomaly report | Flight #, airline, delay, anomaly score, detection reason |
| 3.9 | Save results | Write to `hdfs:///airlines/output/anomalies/` as Parquet |
| 3.10 | Export for dashboard | Also save a local CSV/Parquet copy for Streamlit to read |

> **💡 EVALUATION NOTE:** Anomaly detection is typically unsupervised. To report precision/recall/F1, you need **labelled test data**. Consider manually labelling a sample of records (e.g., flights with delay > 180 min as known anomalies) to create a ground-truth test set.

### Phase 4 — Dashboard Development
> **Goal:** Build an interactive Streamlit dashboard displaying analytics and anomalies.

| # | Task | Details |
|---|---|---|
| 4.1 | Dashboard layout | Design sections: Overview, Delay Analysis, Anomalies, Reports |
| 4.2 | Load data | Read processed results (Parquet/CSV) into Pandas |
| 4.3 | Overview section | KPI cards: total flights, normal, anomalous, cancelled |
| 4.4 | Delay analysis section | Bar chart (avg delay per airline), line chart (monthly trends), map (airport delays) |
| 4.5 | Anomaly section | Table of flagged flights with score and reason; scatter plot of delay distribution |
| 4.6 | Filters | Sidebar: airline, airport, date range, flight number, delay category |
| 4.7 | Reports section | Downloadable CSV of anomaly records |
| 4.8 | Styling | Clean layout, colour-coded anomaly indicators |
| 4.9 | Test dashboard | Verify all filters, charts, and tables work correctly |

### Phase 5 — Testing & Demonstration
> **Goal:** Validate the system, measure performance, and prepare for presentation.

| # | Task | Details |
|---|---|---|
| 5.1 | Functional testing | Verify each module end-to-end |
| 5.2 | Dataset size test | Run with 1 month, 3 months, 6 months, 1 year of data |
| 5.3 | Processing time measurement | Record Spark job duration for each dataset size |
| 5.4 | YARN demonstration | Show YARN RM UI with running/completed Spark applications |
| 5.5 | Scalability analysis | Chart: dataset size vs. processing time |
| 5.6 | Model evaluation | Precision, recall, F1 on labelled test subset |
| 5.7 | Demo workflow | Full live walkthrough: upload → process → detect → dashboard |
| 5.8 | Prepare presentation slides | Architecture diagram, results, screenshots |

---

## 6. Project Folder Structure

```
Airlines-Data-Analytics/
│
├── dataset/
│   ├── raw/                        ← Downloaded BTS CSV files
│   └── processed/                  ← Locally cached processed data
│
├── hadoop/
│   └── configuration/              ← Hadoop XML config files (reference copies)
│       ├── core-site.xml
│       ├── hdfs-site.xml
│       ├── yarn-site.xml
│       └── mapred-site.xml
│
├── ingestion/
│   └── upload_to_hdfs.py           ← Script to upload CSVs to HDFS
│
├── processing/
│   ├── data_cleaning.py            ← PySpark: dedup, NaN handling, type conversion
│   └── feature_engineering.py      ← PySpark: derived features
│
├── anomaly_detection/
│   ├── zscore.py                   ← Z-Score anomaly detection
│   ├── isolation_forest.py         ← Isolation Forest model (primary)
│   └── business_rules.py           ← Rule-based anomaly flags
│
├── dashboard/
│   └── app.py                      ← Streamlit dashboard application
│
├── output/
│   ├── anomalies/                  ← Detected anomaly result files
│   └── reports/                    ← Generated summary reports
│
├── tests/
│   ├── test_cleaning.py            ← Unit tests for data cleaning
│   ├── test_anomaly.py             ← Unit tests for anomaly detection
│   └── test_dashboard.py           ← Dashboard smoke tests
│
├── docs/
│   ├── architecture_diagram.png    ← Architecture visual
│   └── seminar_explanation.md      ← Seminar presentation script
│
├── requirements.txt                ← Python dependencies
├── plan.md                         ← THIS FILE — Master project plan
└── README.md                       ← Project overview and setup instructions
```

---

## 7. Hardware & Software Requirements

### Hardware (Minimum for Student Setup)

| Component | Minimum | Recommended |
|---|---|---|
| RAM | 8 GB | 16 GB |
| Processor | Intel i5 / Ryzen 5 | Intel i7 / Ryzen 7 |
| Storage | 20 GB free | 30+ GB free |
| Network | Not required for pseudo-distributed | Required for multi-node |

### Software

| Software | Required Version | Notes |
|---|---|---|
| OS | Ubuntu Linux (20.04/22.04) | Use WSL2 on Windows |
| Java JDK | 8 or 11 | Hadoop dependency |
| Apache Hadoop | 3.3.x | HDFS + YARN |
| Apache Spark | 3.x (compatible with Hadoop) | Distributed processing |
| Python | 3.8+ | ML and dashboard |
| pip packages | pandas, scikit-learn, streamlit, plotly, numpy, scipy | See `requirements.txt` |

### Deployment Mode

| Mode | Description | Suitable For |
|---|---|---|
| **Pseudo-distributed** ✅ | Single machine, all daemons run locally | College demo on laptop |
| Fully distributed | Multiple machines in a cluster | Production / advanced demo |
| Cloud (AWS EMR, GCP Dataproc) | Managed Hadoop cluster | If cloud access available |

> **RECOMMENDED:** Pseudo-distributed mode on a single laptop running Ubuntu (or WSL2). This lets you demonstrate HDFS and YARN without needing multiple machines.

---

## 8. Anomaly Detection — Detailed Design

### 8.1 Primary Method: Isolation Forest

```
Input: Scaled Feature Matrix
  (DepDelay, ArrDelay, Distance, ActualElapsedTime, TaxiOut)
       │
       ▼
  Isolation Forest Model
  (contamination=0.02, random_state=42)
       │
       ▼
  Prediction ──► 1  = Normal Record
             ──► -1 = Anomaly Flagged → Anomaly Score Calculated
```

- **Why Isolation Forest?** Detects multivariate anomalies (unusual *combinations* of features, not just extreme single values).
- **Contamination = 0.02:** Assumes roughly 2% of records are anomalies. This is a tunable hyperparameter.

### 8.2 Supporting Method: Z-Score

- Applied per-column (primarily on `ArrDelay`)
- Threshold: |Z| > 3 → flagged
- **Example:** Mean delay = 20 min, StdDev = 10 min, Actual delay = 80 min → Z = 6.0 → **Anomaly**

### 8.3 Supporting Method: Business Rules

| Rule | Condition | Rationale |
|---|---|---|
| Extreme delay | Delay > 180 minutes | Well beyond normal operating range |
| Mass cancellation | Airport cancellation rate > 20% in a day | Suggests airport-level incident |
| Duration anomaly | Flight duration > 2× average for that route | Potential diversion or data error |

### 8.4 Combined Scoring

Each record gets a composite flag indicating which methods flagged it:

| Flag | Meaning |
|---|---|
| `IF_ANOMALY` | Flagged by Isolation Forest |
| `ZSCORE_ANOMALY` | Flagged by Z-Score |
| `RULE_ANOMALY` | Flagged by business rules |
| `MULTI_ANOMALY` | Flagged by 2+ methods (highest confidence) |

---

## 9. Performance Evaluation Plan

### 9.1 Model Evaluation Metrics

| Metric | Formula | What It Measures |
|---|---|---|
| Precision | TP / (TP + FP) | How many flagged anomalies are real |
| Recall | TP / (TP + FN) | How many real anomalies were caught |
| F1-Score | 2 × (P × R) / (P + R) | Balance of precision and recall |

> **IMPORTANT:** Since Isolation Forest is **unsupervised**, you need a **labelled test set** to compute these metrics. Create one by manually labelling a sample (e.g., delays > 180 min = known anomaly, plus some random normal records).

### 9.2 System Performance Metrics

| Metric | How to Measure |
|---|---|
| Processing time | Record Spark job duration from YARN RM UI |
| Scalability | Plot processing time vs. dataset size (1 mo, 3 mo, 6 mo, 12 mo) |
| Resource utilization | Monitor CPU/memory via YARN NodeManager metrics |
| Throughput | Records processed per second |

### 9.3 Comparative Analysis

| Comparison | Purpose |
|---|---|
| Local Pandas vs. PySpark-on-YARN | Demonstrate distributed processing advantage |
| Z-Score only vs. Isolation Forest | Show ML detects more nuanced anomalies |
| 1 worker vs. multiple containers | Show YARN resource scaling (if multi-node) |

---

## 10. YARN Deep-Dive — What to Demonstrate

> **⚠️ The SINGLE MOST IMPORTANT THING during your demo is proving that YARN actually manages your Spark job. Don't just mention Hadoop in the report.**

### What to Show

1. **YARN ResourceManager Web UI** (port 8088)
   - Running applications list
   - Your `AirlineAnalytics` Spark job visible
   - Resource allocation (memory, vCores)

2. **`yarn application -list`** output showing your job

3. **Spark submit command** with `--master yarn`:
   ```bash
   spark-submit --master yarn --deploy-mode client processing/data_cleaning.py
   ```

4. **YARN application logs** after job completion:
   ```bash
   yarn logs -applicationId <app_id>
   ```

5. **Screenshot evidence** of YARN managing the job (for project report)

---

## 11. Risk & Limitations

| # | Limitation | Mitigation |
|---|---|---|
| 1 | Dataset quality affects anomaly detection accuracy | Thorough data cleaning in Phase 2 |
| 2 | Anomalies ≠ errors/fraud (could be weather events) | Note this caveat; add weather context if possible |
| 3 | Isolation Forest may produce false positives | Use combined scoring (IF + Z-Score + Rules) |
| 4 | BTS data is U.S. airlines only | Acknowledge scope; Indian airline data needs separate source |
| 5 | Pseudo-distributed mode doesn't show real multi-node scaling | Acknowledge; optionally test on cloud |
| 6 | No fuel consumption or sensor data in BTS dataset | Don't claim aircraft monitoring capability |
| 7 | Unsupervised ML — can't claim accuracy without labels | Create manual labelled test set for evaluation |

---

## 12. Real-World Extensions (Future Scope)

| Extension | Description |
|---|---|
| Flight monitoring | Real-time unusual delay detection |
| Airport analytics | Congestion and cancellation pattern analysis |
| Ticketing analytics | Unusual booking/pricing pattern detection |
| Aircraft monitoring | Sensor data anomaly detection (requires separate dataset) |
| Financial analytics | Airline expenditure anomaly tracking |
| Indian airlines | Integrate DGCA data for Indian domestic flights |

---

## 13. Seminar Presentation Script

> **Ready-to-use explanation for your seminar:**

*"Our project is Airlines Data Analytics using a YARN approach to anomaly detection.*

*The main purpose is to analyse large amounts of airline flight data and identify unusual patterns such as unexpected flight delays and cancellations.*

*First, we collect airline datasets from the Bureau of Transportation Statistics and store them in Hadoop Distributed File System.*

*Then, Hadoop YARN manages the computing resources required for processing this data across distributed containers.*

*We use Apache Spark, running in YARN mode, to clean and process the flight records in parallel.*

*After processing, we apply machine learning — specifically Isolation Forest — along with statistical Z-Score analysis and business rules to detect unusual flight activities.*

*Finally, the detected anomalies and analytical results are displayed through an interactive Streamlit dashboard where users can filter by airline, airport, date, and delay category.*

*This system demonstrates how Big Data technologies can help airlines analyse large datasets efficiently and identify unusual operational patterns that would be difficult to spot manually."*

---

## 14. Key Decisions & Open Questions

| # | Decision / Question | Current Status |
|---|---|---|
| 1 | **Project type:** Mini project, major project, or seminar? | ❓ To be decided |
| 2 | **Runtime environment:** Laptop (pseudo-distributed), cluster, or cloud? | ❓ To be decided |
| 3 | **OS:** Native Ubuntu, WSL2, or VM? | Recommend Ubuntu / WSL2 |
| 4 | **Dataset size:** Start with 1 month, scale to how much? | Recommend start 1 month, scale to 1 year |
| 5 | **Contamination rate:** 0.02 (2%) initial setting — tune later? | Yes, tune in Phase 3 |
| 6 | **Evaluation labels:** Manually label test set? | Required for precision/recall metrics |

---

## 15. Timeline Estimate

| Phase | Duration | Deliverables |
|---|---|---|
| Phase 1: Environment Setup | 1–2 weeks | Hadoop + YARN + Spark running |
| Phase 2: Dataset Preparation | 1 week | Data ingested, cleaned, features engineered |
| Phase 3: Anomaly Detection | 1–2 weeks | Three methods implemented, results compared |
| Phase 4: Dashboard | 1 week | Streamlit app with all sections |
| Phase 5: Testing & Demo | 1 week | Performance benchmarks, presentation ready |
| **Total** | **5–7 weeks** | **Complete working project** |

---

## 16. References

1. BTS Airline On-Time Statistics — https://www.transtats.bts.gov/
2. Apache Hadoop YARN Documentation — https://hadoop.apache.org/docs/current/hadoop-yarn/hadoop-yarn-site/
3. Apache Spark Documentation — https://spark.apache.org/docs/latest/
4. Scikit-learn Isolation Forest — https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html
5. Streamlit Documentation — https://docs.streamlit.io/

---

> **✅ Next step:** Answer the two open questions (project type & runtime environment), then we start implementing Phase 1.
