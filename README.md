# Predictive Maintenance Pipeline for Rotating Equipment

NASA C-MAPSS FD001 turbofan degradation analytics for rotating equipment health monitoring, Remaining Useful Life prediction, anomaly detection, and maintenance prioritisation.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Portfolio Summary

This is a mechanical engineering portfolio project demonstrating predictive maintenance using Python. It uses the public NASA C-MAPSS FD001 run-to-failure engine degradation dataset to show how time-series sensor data can support machinery health monitoring workflows.

The project produces Remaining Useful Life predictions, asset health categories, anomaly indicators, maintenance priority ranking, and a Streamlit dashboard for decision-support presentation. The dashboard translates model outputs into a reviewer-friendly view of equipment condition, maintenance urgency, and engineering interpretation.

This is a portfolio demonstration, not a validated industrial deployment.

---

## Dashboard Preview

### Header and Project Note
![Header and Project Note](outputs/dashboard_screenshots/01_header_and_project_note.png)

### KPI and Model Performance Cards
![KPI and Model Performance Cards](outputs/dashboard_screenshots/02_kpi_and_model_performance_cards.png)

### Asset Health Table
![Asset Health Table](outputs/dashboard_screenshots/03_asset_health_table.png)

### Health Status Chart
![Health Status Chart](outputs/dashboard_screenshots/04_health_status_chart.png)

### Anomaly Overview
![Anomaly Overview](outputs/dashboard_screenshots/05_anomaly_overview.png)

### RUL Prediction View
![RUL Prediction View](outputs/dashboard_screenshots/06_rul_prediction_view.png)

### Priority Maintenance Table with Engineering Interpretation
![Priority Maintenance Table with Engineering Interpretation](outputs/dashboard_screenshots/07_priority_maintenance_and_interpretation.png)

---

## Engineering Value Demonstrated

- Sensor-based equipment health monitoring
- Remaining Useful Life prediction
- Asset health classification: Normal / Watch / Critical
- Maintenance priority ranking
- Anomaly detection using operating and sensor features
- Unit-based train/test split to reduce leakage
- Reproducible Python scripts and unit tests
- Streamlit dashboard for decision-support presentation

---

## How to Run Locally

### Setup

```bash
pip install -r requirements.txt
```

### Regenerate Pipeline Outputs

Raw NASA FD001 training data is not committed. To regenerate from scratch, place `train_FD001.txt` in `data/raw/`.

```bash
python scripts/preprocess_fd001.py
python scripts/build_features_fd001.py
python scripts/train_rul_fd001.py
python scripts/run_anomaly_fd001.py
python scripts/build_asset_summary_fd001.py
```

Dashboard-ready reviewer output files are committed for convenience, so the dashboard can be reviewed without rerunning the full pipeline.

### Launch Dashboard

```bash
streamlit run app/dashboard.py
```

The local dashboard opens at:

```text
http://localhost:8501
```

### Run Tests

```bash
python -m pytest
```

---

## Project Workflow

1. Load and validate the NASA C-MAPSS FD001 run-to-failure engine data.
2. Compute Remaining Useful Life labels for each unit and operating cycle.
3. Engineer rolling sensor statistics, trends, and cycle progress features.
4. Classify asset health into Normal, Watch, and Critical categories.
5. Train a supervised RUL model using a unit-based train/test split.
6. Run anomaly detection across operating and sensor features.
7. Build a one-row-per-unit asset health summary for dashboard review.
8. Present KPIs, charts, ranked maintenance tables, and engineering interpretation in Streamlit.

---

## Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset**

| Item | Description |
|---|---|
| Source | NASA Prognostics Center of Excellence public dataset |
| Subset | FD001 |
| Operating condition | Single operating condition |
| Fault mode | Single fault mode |
| Training data | 100 engines run to failure |
| Sensor data | 21 sensor measurements plus operating settings |
| Target | Remaining Useful Life in cycles |

The turbofan dataset is used here as a public proxy for rotating equipment degradation. The same predictive maintenance concepts apply to machinery health monitoring workflows such as sensor trending, condition monitoring, anomaly review, and maintenance planning.

---

## Key Outputs

| Output | Purpose |
|---|---|
| `outputs/asset_health_summary.csv` | Dashboard-ready asset health, RUL, anomaly, and maintenance summary |
| `outputs/model_metrics.json` | RUL model evaluation metrics |
| `outputs/rul_predictions.csv` | Actual versus predicted RUL records |
| `outputs/anomaly_results.csv` | Cycle-level anomaly labels and anomaly scores |
| `models/rul_model_fd001.joblib` | Trained RUL model artifact |
| `models/anomaly_model_fd001.joblib` | Trained anomaly detection model artifact |

---

## Model Evaluation Note

Metrics are generated from a single 80/20 unit-based split. Values may vary between training runs. This is a public dataset portfolio demonstration, not a validated industrial deployment.

---

## Repository Structure

```text
predictive-maintenance-pipeline/
|-- app/
|   |-- dashboard.py
|-- data/
|   |-- raw/
|   |-- processed/
|-- docs/
|-- models/
|-- outputs/
|   |-- dashboard_screenshots/
|-- scripts/
|   |-- preprocess_fd001.py
|   |-- build_features_fd001.py
|   |-- train_rul_fd001.py
|   |-- run_anomaly_fd001.py
|   |-- build_asset_summary_fd001.py
|-- src/
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- feature_engineering.py
|   |-- health_classification.py
|   |-- model_training.py
|   |-- model_evaluation.py
|   |-- anomaly_detection.py
|   |-- asset_summary.py
|-- tests/
|-- README.md
```

---

## Technologies

| Tool | Purpose |
|---|---|
| Python | Core programming language |
| Pandas and NumPy | Data preparation and numerical analysis |
| Scikit-learn | Model utilities, anomaly detection, and metrics |
| XGBoost | Remaining Useful Life regression model |
| Plotly | Interactive dashboard charts |
| Streamlit | Dashboard application |
| Pytest | Unit test suite |
| Joblib | Model persistence |

---

## Scope

This project is a portfolio demonstration using public data. It is not connected to live industrial systems, company data, or production maintenance workflows. The outputs are intended to demonstrate engineering judgment, Python implementation, reproducibility, and decision-support presentation for predictive maintenance.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
