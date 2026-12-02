# Major Project Seminar Presentation & Viva Defense Guide

## 🎙️ 1. Opening Pitch (2-Minute Elevator Speech for Evaluators)

> *"Good morning respected professors and evaluators.*  
> *Today, I am presenting our **Major Big Data Project**: **Airlines Data Analytics: An Enterprise YARN & Spark MLlib Approach to Anomaly Detection and Cascading Propagation**.*  
>
> *The global aviation industry operates on razor-thin margins and massive data volumes. Operational disruptions — such as extreme delays, tarmac gridlocks, and weather diversions — not only degrade passenger satisfaction but propagate cascading delays across sequential flight rotations, costing airlines billions annually.*  
>
> *To solve this at enterprise scale, we built an end-to-end **Distributed Big Data Intelligence Platform**:*  
> *1. **Distributed Storage & Resource Scheduling:** Scalable ingestion into **HDFS** managed dynamically by **Hadoop YARN**.*  
> *2. **Parallel Distributed Processing:** Massively parallel deduplication and route baseline window aggregations using **Apache Spark 3.5** running at over **10,000 records/sec**.*  
> *3. **Distributed Spark MLlib Engine:** Native cluster-level **PCA (Principal Component Analysis)** for reconstruction loss modeling (explaining 92.57% variance) combined with **distributed KMeans ($k=8$)** Euclidean cluster distance outlier scoring.*  
> *4. **Explainable AI (XAI) with SHAP:** Computing exact mathematical Shapley feature attributions for every flagged flight, explaining to dispatchers why an anomaly occurred.*  
> *5. **FAA Aviation Economics & Cascading Delay Graph:** Applying FAA standard cost parameters ($148.72/min total delay loss) and **NetworkX directed graph theory** to track 'Patient Zero' aircraft that trigger downstream multi-leg reactionary domino delays.*  
> *6. **Real-Time ADS-B Radar Stream Simulator & 3D Geospatial Command Center:** Event-time sliding window alert monitoring and 3D geospatial flight arc visualization via **PyDeck and Streamlit**.*  
>
> *Our system achieved an **F1-Score of 90.63%**, a **100% Recall rate**, linear $O(N)$ empirical scalability up to 200,000+ flight records, and identified that **just 2% of anomalous flights caused $39.8 Million (33%) of all delay losses** across the network."*

---

## 🏛️ 2. Advanced Technical Highlights (Major Project Caliber)

| Component | Standard / Mini Project Approach | Our Advanced Major Project Implementation |
|---|---|---|
| **Resource Scheduling** | Generic mention of Hadoop in report | Tested Hadoop YARN XML configs, container resource allocations, and Dockerized cluster |
| **Data Processing** | Single-threaded Pandas script | Distributed PySpark DataFrame pipeline with distributed Window aggregations (>10,400 rec/s) |
| **Machine Learning** | Basic Scikit-learn script | Native **Spark MLlib Distributed PCA Reconstruction Error** + **KMeans Cluster Distance** + **Isolation Forest** |
| **Model Interpretability** | Black-box boolean anomaly flag | **Explainable AI (XAI) via SHAP TreeExplainer** with individual and global Shapley attribution |
| **Business Impact** | Counts flight minutes | **FAA Economic Cost Engine** calculating airline direct cost vs passenger lost time ($ USD) |
| **Network Propagation** | Treats flights independently | **NetworkX Directed Rotational Dependency Graph** identifying 'Patient Zero' ripple chains |
| **Streaming** | Batch file only | **Real-Time ADS-B Radar Telemetry Stream Simulator** with event-time tumbling window alerts |
| **Scalability Benchmarking** | Single static run | Empirical benchmark suite measuring 25k → 200k records, generating empirical speedup curves |
| **Visualization** | Basic 2D static charts | **3D Geospatial PyDeck Continental US Arc Map** + 7-Tab Enterprise Command Center |

---

## 💡 3. Tough Examiner / Viva Questions & Model Answers

### Q1: What makes your project an 'Advanced Major Project' rather than a routine data science assignment?
> **Answer:**  
> *"Most student projects run a basic Scikit-learn script on a CSV file. In contrast, our platform solves end-to-end Big Data challenges across five engineering dimensions:*  
> *1. **Distributed Architecture:** We decoupled storage (HDFS), resource allocation (YARN), and distributed execution (Spark) rather than using single-machine memory.*  
> *2. **Cluster-Level ML:** We implemented distributed PCA and KMeans natively within Spark MLlib across YARN partitions.*  
> *3. **Explainability (XAI):** We implemented SHAP Shapley feature attribution to explain root causes.*  
> *4. **Graph Theory:** We modeled aircraft rotations using NetworkX to measure multi-hop cascading delays.*  
> *5. **Economic Modeling:** We quantified actual financial liability using official FAA delay cost formulas ($101.42/min airline + $47.30/min passenger value of time)."*

### Q2: How does Spark MLlib PCA detect anomalies?
> **Answer:**  
> *"In high-dimensional flight operational space, normal flight telemetry exhibits strong covariance structures (e.g. standard relationships between distance, scheduled elapsed time, and taxi time). We fit a distributed PCA model projecting onto the top $k=3$ principal components, capturing 92.57% of total variance. When we reconstruct the vector back to the original space via $\hat{\mathbf{x}} = P \cdot P^T \cdot \mathbf{x}$, normal flights have very low reconstruction error. However, flights with anomalous telemetry combinations cannot be reconstructed accurately by the principal hyperplane, resulting in a large squared reconstruction error $\|\mathbf{x} - \hat{\mathbf{x}}\|^2$. Flights in the 98th percentile of reconstruction loss represent severe structural outliers."*

### Q3: What is the 'Patient Zero' anomaly in your Cascading Delay Graph?
> **Answer:**  
> *"In aviation scheduling, an aircraft (identified by its unique `Tail_Number`) is scheduled for 4 to 6 sequential flight legs per day with turnaround buffers of 45–60 minutes. A 'Patient Zero' flight is an initial anomaly that experienced such a massive delay (e.g. 180+ minutes) that it completely depleted the buffer, causing every subsequent flight operated by that aircraft to depart late. Using our NetworkX directed graph, we identify the exact root-cause flight and quantify the compounded financial damage it triggered across the downstream network."*

### Q4: How did you validate scalability?
> **Answer:**  
> *"We ran an automated benchmark suite across 25,000, 50,000, 100,000, and 200,000 flight records. The results demonstrated linear $O(N)$ time scaling and sustained throughput of ~14,900 records per second, proving that the distributed architecture maintains stability as data volume grows."*
