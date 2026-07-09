# Predictive Maintenance Pipeline for Rotating Equipment

**NASA Turbofan Degradation Analytics for LNG, Oil & Gas, and Power Generation Machinery Health Monitoring**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Quick Overview

A portfolio project demonstrating **predictive maintenance for rotating equipment** using the public NASA C-MAPSS turbofan engine degradation dataset. Built by a Mechanical Engineering graduate targeting Operations Technical roles in LNG, Oil & Gas, power generation, and mining.

### What It Does

- Ingests and cleans 21-sensor time-series data from 100 run-to-failure turbofan engines
- Engineers degradation features (rolling statistics, trends, slopes)
- Trains an XGBoost model to predict Remaining Useful Life (RUL) in operating cycles
- Detects sensor anomalies using statistical methods
- Classifies asset health into **Normal**, **Watch**, or **Critical** tiers
- Prioritises maintenance actions: **Immediate**, **Scheduled**, or **Monitor**
- Displays everything in an interactive Streamlit dashboard

### Why This Matters for Operations Technical

In an LNG plant, a gas turbine driver for a refrigeration compressor is mechanically analogous to the turbofan engines in this dataset. The concepts demonstrated here — sensor trending, degradation monitoring, anomaly detection, and condition-based maintenance prioritisation — are directly transferable to **process surveillance**, **machinery health monitoring**, **mechanical integrity**, and **reliability engineering** in any industrial rotating equipment environment.

---

## Quick Start

### Prerequisites

- Python 3.11 or later
- pip (Python package manager)

### Setup

```bash
# From your local checkout
cd predictive-maintenance-pipeline

# Install dependencies
pip install -r requirements.txt

# Place the NASA C-MAPSS FD001 training file in the data/raw/ directory
# Expected location: data/raw/train_FD001.txt
# Download from: https://data.nasa.gov/dataset/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6

# Run the preprocessing pipeline (Phase 2)
python scripts/preprocess_fd001.py

# Build features and classify health (Phase 3)
python scripts/build_features_fd001.py

# Train the RUL prediction model (Phase 4)
python scripts/train_rul_fd001.py

# Run anomaly detection (Phase 5)
python scripts/run_anomaly_fd001.py

# Build final asset health summary (Phase 5)
python scripts/build_asset_summary_fd001.py

# Run tests
python -m pytest tests/ -v
```

### Single Command Demo

After setup:
```bash
streamlit run app/dashboard.py
```

Opens in your browser at `http://localhost:8501`

---

## Phase 2: Data Ingestion & Preprocessing (Implemented)

### Modules

| File | Purpose |
|---|---|
| `src/config.py` | Project constants — paths, RUL cap, column names |
| `src/data_loader.py` | Load and parse NASA C-MAPSS FD001 .txt files |
| `src/preprocessing.py` | Validate columns, compute RUL, cap RUL, drop constant sensors |
| `scripts/preprocess_fd001.py` | End-to-end preprocessing script |
| `tests/test_data_loader.py` | Unit tests for data loader (uses synthetic data) |
| `tests/test_preprocessing.py` | Unit tests for preprocessing (uses synthetic data) |

### Where to Place the Dataset

Download `train_FD001.txt` from the [NASA C-MAPSS dataset](https://data.nasa.gov/dataset/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6) and place it at:

```
data/raw/train_FD001.txt
```

### Commands

```bash
# Run the preprocessing pipeline
python scripts/preprocess_fd001.py

# Run all tests
python -m pytest tests/ -v

# Run a specific test file
python -m pytest tests/test_data_loader.py -v
python -m pytest tests/test_preprocessing.py -v
```

### What It Does

1. **Loads** the 26-column whitespace-separated C-MAPSS file.
2. **Validates** all required columns are present.
3. **Computes Remaining Useful Life (RUL):** `RUL = max_cycles - current_cycles`.
4. **Caps RUL** at 125 cycles so early healthy cycles don't skew the model.
5. **Drops** constant or near-constant sensor columns (variance < 0.01).
6. **Saves** the processed CSV to `data/processed/train_FD001_processed.csv`.

### Output

After running `python scripts/preprocess_fd001.py`:

```
data/processed/train_FD001_processed.csv  ← 26+ columns with RUL
```

---

## Phase 3: Feature Engineering & Health Classification (Implemented)

### Modules

| File | Purpose |
|---|---|
| `src/feature_engineering.py` | Rolling mean/std, sensor trends, cycle progress |
| `src/health_classification.py` | Critical/Watch/Normal tiers, priority, maintenance text |
| `scripts/build_features_fd001.py` | End-to-end feature build + health classification |
| `tests/test_feature_engineering.py` | Unit tests for feature engineering (uses synthetic data) |
| `tests/test_health_classification.py` | Unit tests for health classification (uses synthetic data) |

### Health Classification Thresholds

| Health Tier | RUL Range | Priority | Meaning |
|---|---|---|---|
| **Critical** | RUL ≤ 30 cycles | Priority 1 | Immediate maintenance action needed |
| **Watch** | 31 – 80 cycles | Priority 2 | Monitor closely, plan inspection |
| **Normal** | RUL > 80 cycles | Priority 3 | Routine monitoring |

### Feature Engineering Pipeline

For each engine unit (grouped to avoid data leakage):

1. **Rolling mean** (window=5) — smooths sensor noise, reveals slow drift.
2. **Rolling std** (window=5) — detects increasing sensor instability.
3. **Sensor trend** (linear slope over window=5) — quantifies degradation rate.
4. **Cycle progress** (0 → 1) — normalised time position for each engine.

### Commands

```bash
# Build features and classify health
python scripts/build_features_fd001.py

# Run all tests
python -m pytest tests/ -v

# Run Phase 3 tests only
python -m pytest tests/test_feature_engineering.py tests/test_health_classification.py -v
```

### Output

After running `python scripts/build_features_fd001.py`:

```
data/processed/train_FD001_features.csv  ← engineered features + health_status + health_priority
```

---

## Phase 4: RUL Model Training & Evaluation (Implemented)

### Modules

| File | Purpose |
|---|---|
| `src/model_training.py` | Feature selection, unit-based split, XGBoost training, model persistence |
| `src/model_evaluation.py` | Predictions, MAE/RMSE/R² metrics, JSON/CSV output |
| `scripts/train_rul_fd001.py` | End-to-end training + evaluation script |
| `tests/test_model_training.py` | Unit tests for training pipeline (uses synthetic data) |
| `tests/test_model_evaluation.py` | Unit tests for evaluation (uses synthetic data) |

### How It Works

1. **Feature selection** — automatically excludes ID columns (`unit_number`, `time_in_cycles`), the target (`RUL`), and classification labels (`health_status`, `health_priority`) to prevent data leakage.
2. **Unit-based split** — 80% of engines go to training, 20% to test. Splitting by engine unit (not by row) ensures data from a single engine's run-to-failure trajectory never appears in both sets.
3. **XGBoost Regressor** — 200 trees, max depth 6. Falls back to `RandomForestRegressor` if XGBoost is not installed.
4. **Evaluation** — metrics computed on the held-out test engines only.

### Understanding the Metrics

| Metric | Full Name | What It Tells You |
|---|---|---|
| **MAE** | Mean Absolute Error | Average error in cycles. MAE = 15 means predictions are typically ±15 cycles from the true RUL. |
| **RMSE** | Root Mean Squared Error | Like MAE but penalises large errors more heavily. RMSE > MAE means some predictions had larger misses. |
| **R²** | Coefficient of Determination | How much of the RUL variation the model explains. R² = 0.75 means 75% of the variation is captured. Closer to 1.0 is better. |

### Commands

```bash
# Train the RUL model and evaluate
python scripts/train_rul_fd001.py

# Run all tests
python -m pytest tests/ -v

# Run Phase 4 tests only
python -m pytest tests/test_model_training.py tests/test_model_evaluation.py -v
```

### Output Files

After running `python scripts/train_rul_fd001.py`:

```
models/rul_model_fd001.joblib    ← trained XGBoost model
outputs/model_metrics.json       ← MAE, RMSE, R² (JSON)
outputs/rul_predictions.csv      ← true vs predicted RUL
```

---

## Phase 5: Anomaly Detection & Asset Health Summary (Implemented)

### Modules

| File | Purpose |
|---|---|
| `src/anomaly_detection.py` | Isolation Forest training, anomaly labelling, model persistence |
| `src/asset_summary.py` | Per-unit summary: health, RUL, anomalies, maintenance interpretation |
| `scripts/run_anomaly_fd001.py` | Train anomaly model and flag all cycles |
| `scripts/build_asset_summary_fd001.py` | Build final one-row-per-engine summary |
| `tests/test_anomaly_detection.py` | Unit tests for anomaly detection |
| `tests/test_asset_summary.py` | Unit tests for asset summary |

### How It Works

1. **Anomaly Detection** — Isolation Forest (100 trees, 5% contamination) learns what "normal" sensor behaviour looks like. Cycles with unusual sensor combinations are flagged as anomalous — this could indicate developing faults, sensor drift, or transient operational events.
2. **Asset Summary** — trains and evaluates on full run-to-failure trajectories, then builds the dashboard table from a representative operating snapshot around 65% of each engine unit's life. This avoids displaying only final failure-cycle records where every training unit has RUL = 0.

### Commands

```bash
# Run anomaly detection
python scripts/run_anomaly_fd001.py

# Build the final asset health summary
python scripts/build_asset_summary_fd001.py

# Run all tests
python -m pytest tests/ -v
```

### Output Files

After running both scripts:

```
models/anomaly_model_fd001.joblib  ← trained Isolation Forest model
outputs/anomaly_results.csv        ← all cycles with anomaly labels
outputs/asset_health_summary.csv   ← one row per unit (final deliverable)
```

### Asset Summary Columns

| Column | Description |
|---|---|
| `unit_number` | Engine identifier |
| `time_in_cycles` | Last recorded cycle for this engine |
| `RUL` | Actual remaining useful life (from labels) |
| `predicted_RUL` | Model-predicted RUL (or fallback to actual) |
| `health_status` | Critical / Watch / Normal |
| `health_priority` | 1 (Critical) / 2 (Watch) / 3 (Normal) |
| `anomaly_label` | Normal / Anomaly |
| `anomaly_score` | Continuous score (more negative = more anomalous) |
| `maintenance_interpretation` | Human-readable recommendation |

---

## Project Structure

```
predictive-maintenance-pipeline/
├── data/
│   ├── raw/                  # NASA C-MAPSS FD001 raw data
│   │   └── train_FD001.txt   # ← Place the dataset here
│   └── processed/            # Cleaned + feature-engineered data
├── scripts/
│   ├── preprocess_fd001.py   # Data preprocessing
│   ├── build_features_fd001.py # Feature engineering + health classification
│   ├── train_rul_fd001.py    # RUL model training + evaluation
│   ├── run_anomaly_fd001.py  # Anomaly detection
│   └── build_asset_summary_fd001.py # Final asset health summary
├── src/
│   ├── config.py             # Project constants and paths
│   ├── data_loader.py        # Load and parse C-MAPSS .txt files
│   ├── preprocessing.py      # RUL labels, validation, capping, sensor cleanup
│   ├── feature_engineering.py # Rolling stats, trends, cycle progress
│   ├── health_classification.py # Health tiers, priority, maintenance text
│   ├── model_training.py     # Feature selection, unit split, XGBoost training
│   ├── model_evaluation.py   # Predictions, metrics, output saving
│   ├── anomaly_detection.py  # Isolation Forest anomaly detection
│   └── asset_summary.py      # Per-unit asset health summary
├── tests/
│   ├── test_data_loader.py   # Tests for data_loader.py
│   ├── test_preprocessing.py # Tests for preprocessing.py
│   ├── test_feature_engineering.py # Tests for feature_engineering.py
│   ├── test_health_classification.py # Tests for health_classification.py
│   ├── test_model_training.py # Tests for model_training.py
│   ├── test_model_evaluation.py # Tests for model_evaluation.py
│   ├── test_anomaly_detection.py # Tests for anomaly_detection.py
│   └── test_asset_summary.py  # Tests for asset_summary.py
├── models/                   # Trained model artifacts
├── outputs/                  # Demo exports and screenshots
├── docs/
│   ├── PROJECT_BLUEPRINT.md  # Architecture and implementation plan
│   └── EXXONMOBIL_ALIGNMENT.md # Domain mapping for ExxonMobil Ops Tech
└── notebooks/                # Exploratory analysis notebooks
```

---

## Technologies

| Tool | Purpose |
|---|---|
| **Python 3.11** | Core programming language |
| **Pandas & NumPy** | Data processing and numerical computing |
| **XGBoost** | Remaining Useful Life prediction model |
| **Scikit-learn** | Scaling, anomaly detection, evaluation metrics |
| **Plotly** | Interactive visualisations |
| **Streamlit** | Dashboard framework |
| **Joblib** | Model persistence |

---

## Dashboard

The Streamlit dashboard is a recruiter-ready view of the precomputed Phase 2-5 outputs. It demonstrates how NASA C-MAPSS FD001 engine degradation data can be translated into rotating equipment health monitoring, process surveillance, anomaly review, RUL prediction, and maintenance prioritisation.

Run it locally with:

```bash
streamlit run app/dashboard.py
```

The dashboard requires these existing files and does not retrain models:

```
outputs/asset_health_summary.csv
outputs/model_metrics.json
outputs/rul_predictions.csv
```

It can also use this optional cycle-level anomaly output when present:

```
outputs/anomaly_results.csv
```

The model is trained on the full run-to-failure trajectories. The dashboard
summary uses a representative operating snapshot around 65% of each unit's life,
so the fleet view behaves like an active equipment review rather than showing
every unit at its final failure cycle. At that snapshot, it is acceptable for the
dashboard to show Watch/Normal assets and no Critical/Anomaly assets; later-life
snapshots or a different snapshot strategy may surface Critical/Anomaly cases.

Recommended screenshots to capture for a portfolio:

1. Full dashboard header with KPI cards
2. Asset health overview table and health status chart
3. Anomaly overview chart
4. RUL prediction distribution and lowest-RUL asset table
5. Priority maintenance table with the engineering interpretation section

To stop Streamlit, return to the terminal where it is running and press `Ctrl + C`.

---

## Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset**

- **Source:** NASA Prognostics Center of Excellence (public domain)
- **Subset:** FD001 — single operating condition, single fault mode (High-Pressure Compressor degradation)
- **Training:** 100 engines, each run to failure (20,631 total cycles)
- **Sensors:** 21 measurements — temperatures, pressures, speeds, ratios
- **Why turbofans?** Mechanically analogous to industrial gas turbines used in LNG liquefaction, power generation, and pipeline compression

---

## Key Results

*Metrics updated after each training run.*

Metrics are generated from a single 80/20 unit-based split. Values may vary between training runs. This is a public dataset portfolio demonstration, not a validated industrial deployment.

| Metric | Target | Typical (FD001) |
|---|---|---|
| RMSE (cycles) | < 25 | ~18-22 |
| MAE (cycles) | < 20 | ~14-18 |
| R² | > 0.65 | ~0.70-0.78 |

---

## Scope and Honesty

**What this project IS:**
- A portfolio demonstration of predictive maintenance concepts using public NASA data
- Built by a Mechanical Engineering graduate for Operations Technical job applications
- Transferable concepts applicable to LNG, Oil & Gas, power generation, and mining rotating equipment

**What this project is NOT:**
- Not deployed at any industrial site
- Not connected to any company data (NiuPower or otherwise)
- Not a production system or commercial product
- Not a claim of industrial experience

---

## Author

**Samuel Talpa Kramer**
- Mechanical Engineering Graduate
- Targeting: Graduate Engineer — Operations Technical, ExxonMobil PNG

---

## License

MIT License — see [LICENSE](LICENSE) file.

---

*Built as a professional portfolio project. Questions? Open an issue or connect on LinkedIn.*
