# Project Blueprint

## Operations Technical Predictive Maintenance Pipeline for Rotating Equipment

**NASA Turbofan Degradation Analytics for LNG, Oil & Gas, and Power Generation Machinery Health Monitoring**

---

## As-Built Source of Truth

This document describes the current as-built repository. The source files in
`src/`, the runnable scripts in `scripts/`, and the Streamlit entry point in
`app/dashboard.py` are the source of truth for implementation details. If a
future plan or note conflicts with the code, use the repository source files and
tests as authoritative.

---

## Project Identity

| Field | Value |
|---|---|
| **Project Title** | Operations Technical Predictive Maintenance Pipeline for Rotating Equipment |
| **Repository Name** | `predictive-maintenance-pipeline` |
| **Author** | Samuel Talpa Kramer |
| **Target Role** | Graduate Engineer - Operations Technical |
| **Discipline Focus** | Mechanical Engineering - Reliability, Maintenance, Machinery Health, Process Surveillance |
| **Version** | 1.0 - Portfolio MVP |

---

## Executive Summary

This project demonstrates predictive maintenance concepts for rotating equipment
using the public NASA C-MAPSS FD001 turbofan degradation dataset. The pipeline
loads time-series sensor data, computes Remaining Useful Life (RUL), engineers
degradation features, trains an RUL prediction model, detects sensor anomalies,
classifies asset health, and builds a Streamlit dashboard for maintenance review.

The project is a public dataset portfolio demonstration. It is not a validated
industrial deployment and does not use proprietary or company data.

---

## As-Built Pipeline

1. **Raw data placement**
   - Input: `data/raw/train_FD001.txt`
   - The raw NASA file is downloaded manually and is ignored by Git.

2. **Preprocessing**
   - Script: `scripts/preprocess_fd001.py`
   - Modules: `src/data_loader.py`, `src/preprocessing.py`
   - Output: `data/processed/train_FD001_processed.csv`

3. **Feature engineering and health classification**
   - Script: `scripts/build_features_fd001.py`
   - Modules: `src/feature_engineering.py`, `src/health_classification.py`
   - Output: `data/processed/train_FD001_features.csv`

4. **RUL model training and evaluation**
   - Script: `scripts/train_rul_fd001.py`
   - Modules: `src/model_training.py`, `src/model_evaluation.py`
   - Outputs: `models/rul_model_fd001.joblib`, `outputs/model_metrics.json`, `outputs/rul_predictions.csv`

5. **Anomaly detection**
   - Script: `scripts/run_anomaly_fd001.py`
   - Module: `src/anomaly_detection.py`
   - Outputs: `models/anomaly_model_fd001.joblib`, `outputs/anomaly_results.csv`

6. **Asset health summary**
   - Script: `scripts/build_asset_summary_fd001.py`
   - Module: `src/asset_summary.py`
   - Output: `outputs/asset_health_summary.csv`
   - The default summary selects a representative operating snapshot around 65% of each unit's life instead of the final failure cycle.

7. **Dashboard**
   - Entry point: `app/dashboard.py`
   - Required inputs:
     - `outputs/asset_health_summary.csv`
     - `outputs/rul_predictions.csv`
     - `outputs/model_metrics.json`
   - Optional input:
     - `outputs/anomaly_results.csv`
   - The dashboard reads precomputed outputs only. It does not retrain models.

---

## Current Source Modules

| File | Responsibility |
|---|---|
| `src/config.py` | Project constants and shared paths |
| `src/data_loader.py` | Load and parse NASA C-MAPSS FD001 text files |
| `src/preprocessing.py` | Validate columns, compute RUL, cap RUL, and clean low-variance sensors |
| `src/feature_engineering.py` | Rolling statistics, sensor trends, and cycle progress features |
| `src/health_classification.py` | Normal / Watch / Critical health labels and maintenance text |
| `src/model_training.py` | Feature selection, unit-based split, model training, and persistence |
| `src/model_evaluation.py` | Prediction generation and MAE/RMSE/R2 metric output |
| `src/anomaly_detection.py` | Isolation Forest anomaly scoring and labelling |
| `src/asset_summary.py` | One-row-per-unit dashboard summary and snapshot selection |

---

## Current Scripts

| Script | Purpose |
|---|---|
| `scripts/preprocess_fd001.py` | Build the processed FD001 dataset |
| `scripts/build_features_fd001.py` | Build engineered features and health labels |
| `scripts/train_rul_fd001.py` | Train/evaluate the RUL model and write prediction outputs |
| `scripts/run_anomaly_fd001.py` | Train anomaly detection and write anomaly labels |
| `scripts/build_asset_summary_fd001.py` | Build the final dashboard asset summary |

---

## Repository Structure

```text
predictive-maintenance-pipeline/
├── app/
│   ├── __init__.py
│   └── dashboard.py
├── data/
│   ├── README.md
│   ├── raw/
│   │   └── train_FD001.txt              # ignored raw source data
│   └── processed/
│       ├── train_FD001_processed.csv
│       └── train_FD001_features.csv
├── docs/
│   ├── EXXONMOBIL_ALIGNMENT.md
│   └── PROJECT_BLUEPRINT.md
├── models/
│   └── README.md                        # trained binaries are ignored
├── outputs/
│   ├── README.md
│   ├── asset_health_summary.csv
│   ├── model_metrics.json
│   ├── rul_predictions.csv
│   └── anomaly_results.csv              # optional dashboard enhancement
├── scripts/
│   ├── preprocess_fd001.py
│   ├── build_features_fd001.py
│   ├── train_rul_fd001.py
│   ├── run_anomaly_fd001.py
│   └── build_asset_summary_fd001.py
├── src/
│   ├── __init__.py
│   ├── anomaly_detection.py
│   ├── asset_summary.py
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── health_classification.py
│   ├── model_evaluation.py
│   ├── model_training.py
│   └── preprocessing.py
└── tests/
    ├── test_anomaly_detection.py
    ├── test_asset_summary.py
    ├── test_dashboard_data.py
    ├── test_data_loader.py
    ├── test_feature_engineering.py
    ├── test_health_classification.py
    ├── test_model_evaluation.py
    ├── test_model_training.py
    └── test_preprocessing.py
```

---

## Dashboard Snapshot Interpretation

NASA C-MAPSS FD001 training units are run-to-failure histories. If the dashboard
used each unit's final row, every unit would be at failure and the fleet view
would not resemble an active operating review. The as-built asset summary
selects a representative operating point around 65% of each unit's life.

Because of that snapshot strategy, it is acceptable for the dashboard to show
Watch/Normal assets and no Critical/Anomaly assets. Critical or Anomaly cases may
appear at later-life snapshots or under a different snapshot strategy.

---

## Model Metrics Caveat

Metrics are generated from a single 80/20 unit-based split. Values may vary
between training runs. This is a public dataset portfolio demonstration, not a
validated industrial deployment.

---

## Verification Commands

```bash
python -m pytest
python -m py_compile app/dashboard.py src/*.py scripts/*.py
streamlit run app/dashboard.py
```

On Windows PowerShell, compile checks can be run with:

```powershell
$files = @("app\dashboard.py") + (Get-ChildItem src -Filter *.py).FullName + (Get-ChildItem scripts -Filter *.py).FullName
python -m py_compile $files
```

---

## Scope and Honesty

**This project is:**

- A portfolio demonstration using the public NASA C-MAPSS FD001 dataset
- A practical example of condition monitoring, RUL prediction, and maintenance prioritisation
- A local Python and Streamlit application for recruiter review

**This project is not:**

- A production system
- A validated industrial reliability model
- Connected to live plant data
- Based on proprietary or confidential data

---

**End of As-Built Blueprint**
