# ExxonMobil Operations Technical Alignment

## How This Project Maps to ExxonMobil's Graduate Engineer — Operations Technical Role

This document explicitly connects every feature of the Predictive Maintenance Pipeline to the domains listed in the ExxonMobil PNG Graduate Engineer Program — Operations Technical stream.

---

## Domain Mapping

### 1. Process Surveillance

> *"Process surveillance involves continuous monitoring of operating parameters to detect deviations before they become incidents."*

**Project connection:**

| Project Feature | Process Surveillance Equivalent |
|---|---|
| 21-sensor time-series data ingestion | Receiving and processing real-time sensor data from DCS/SCADA |
| Rolling mean and standard deviation trending | Trending operating parameters against baseline |
| Anomaly detection (Isolation Forest + 3-sigma) | Statistical process control — identifying out-of-spec operation |
| Sensor deviation from baseline visualisation | Operator dashboard for early warning |
| Degradation slope calculation | Rate-of-change monitoring for slow-developing faults |

**Interview talking point:**
"In an LNG plant, process surveillance means watching hundreds of sensor points across liquefaction trains. This project demonstrates I understand how to trend sensor data, calculate deviations from normal operating envelopes, and flag anomalies — the same concepts an operations engineer uses daily."

---

### 2. Machinery

> *"Machinery health monitoring for rotating equipment including gas turbines, compressors, pumps, and generators."*

**Project connection:**

| Project Feature | Machinery Health Equivalent |
|---|---|
| NASA turbofan degradation data | Mechanically analogous to industrial gas turbines used in LNG liquefaction |
| RUL prediction (cycles until failure) | Predicting when a compressor or turbine needs overhaul |
| Sensor importance ranking (XGBoost feature importance) | Identifying which vibration/temperature/pressure sensors are most indicative of impending failure |
| Degradation pattern analysis | Recognising failure modes from sensor signatures |
| Run-to-failure trajectory visualisation | Tracking machinery condition from healthy to degraded to failed |

**Interview talking point:**
"A turbofan engine and an LNG compressor train share the same fundamental rotating machinery physics — bearings, shafts, blades, temperature gradients, vibration. The RUL prediction approach I built on NASA data transfers directly to predicting when an FRF compressor or LM2500 gas turbine driver needs maintenance."

---

### 3. Mechanical Integrity

> *"Mechanical integrity ensures equipment is designed, fabricated, installed, operated, and maintained to contain products and operate safely throughout its lifecycle."*

**Project connection:**

| Project Feature | Mechanical Integrity Equivalent |
|---|---|
| Health classification (Normal / Watch / Critical) | Equipment condition assessment for integrity management |
| Degradation tracking over time | Monitoring wall thickness, corrosion rates, or fatigue accumulation |
| Threshold-based alerts | Triggering inspection at defined condition limits |
| Feature engineering (degradation slopes) | Quantifying the rate of mechanical degradation |
| Maintenance priority based on condition | Risk-based inspection (RBI) — prioritise equipment with highest failure consequence |

**Interview talking point:**
"Mechanical integrity isn't just about inspection — it's about knowing which equipment is degrading fastest and prioritising resources accordingly. My health classification system does exactly that: it translates sensor data into actionable condition categories."

---

### 4. Reliability

> *"Reliability engineering focuses on ensuring equipment performs its required function without failure for a specified period under stated conditions."*

**Project connection:**

| Project Feature | Reliability Equivalent |
|---|---|
| RUL prediction (probabilistic estimate of remaining life) | Reliability-centred maintenance (RCM) — predicting time to failure |
| Feature importance — which sensors best predict failure | Failure mode and effects analysis (FMEA) — identifying leading indicators |
| Model evaluation (RMSE, MAE, R²) | Validating reliability predictions against actual outcomes |
| Run-to-failure data analysis | Weibull analysis / reliability growth modelling |
| Maintenance prioritisation (Immediate / Scheduled / Monitor) | Maintenance strategy selection based on criticality |

**Interview talking point:**
"Reliability is about understanding failure patterns before they happen. My project demonstrates I can take run-to-failure data, extract degradation signals, and build a model that tells you how many operating hours remain before intervention is needed."

---

### 5. Maintenance

> *"Maintenance planning and execution to maximise equipment availability while minimising cost and risk."*

**Project connection:**

| Project Feature | Maintenance Equivalent |
|---|---|
| Priority classification (Immediate / Scheduled / Monitor) | Work order prioritisation in CMMS |
| Recommended actions per engine | Maintenance task planning |
| Timeframe assignment (Immediate: <24h, Scheduled: <7 days, Monitor: >7 days) | Maintenance scheduling and resource allocation |
| CSV export of priority queue | Shift handover report / maintenance backlog |
| Dashboard tab: Maintenance Priority Queue | Visual maintenance planning board |

**Interview talking point:**
"In operations, data is useless unless it drives action. My dashboard doesn't just show predictions — it translates them into a prioritised maintenance queue with recommended actions and timeframes. That's the bridge between analytics and execution."

---

### 6. Instrumentation & Controls

> *"Instrumentation and control systems for process measurement, monitoring, and automation."*

**Project connection:**

| Project Feature | Instrumentation & Controls Equivalent |
|---|---|
| 21-sensor data pipeline (temperatures, pressures, speeds, ratios) | Understanding sensor types, ranges, and signal interpretation |
| Sensor data cleaning (NaN handling, constant-value removal) | Instrument calibration and signal validation |
| Feature engineering from raw sensor readings | Derived variables — calculating secondary parameters from primary measurements |
| Anomaly detection on individual sensor channels | Instrument fault detection — distinguishing process anomaly from sensor failure |
| Operational setting columns (3 settings) | Understanding operating context — sensor readings vary with operating mode |

**Interview talking point:**
"The NASA dataset has 21 sensors measuring temperatures, pressures, speeds, and ratios across the engine. Building a pipeline that ingests, validates, and interprets these signals demonstrates I understand how instrumentation data flows from field device to operational decision."

---

### 7. Computer Networks & Systems

> *"Application of computing and networking to support operational technology environments."*

**Project connection:**

| Project Feature | Computer Systems Equivalent |
|---|---|
| Python data pipeline (pandas, numpy, scikit-learn) | Scripting and automation for operational data processing |
| XGBoost model training pipeline | Building analytical tools on operational data |
| Streamlit web dashboard | Creating operator-facing tools and dashboards |
| CSV export functionality | Data integration with plant systems (historian, CMMS) |
| Git version control, modular code structure | Software engineering best practices in an OT environment |

**Interview talking point:**
"Modern operations engineers need to work with data beyond spreadsheets. I built this entire pipeline in Python — from raw sensor files to an interactive dashboard — demonstrating I can create the kind of analytical tools that support operations technical decision-making."

---

## Why NASA Turbofan Data for an LNG Role?

**The mechanical analogy:**

| Turbofan Component | LNG Plant Equivalent |
|---|---|
| Fan / Low-Pressure Compressor | Axial compressor in gas turbine driver |
| High-Pressure Compressor (HPC) | HPC in LM2500 / FRF compressor train |
| Combustor | Combustion chamber in gas turbine |
| High-Pressure Turbine | HP turbine driving compressor |
| Low-Pressure Turbine | LP turbine / power turbine |
| Exhaust nozzle | HRSG inlet (combined cycle) |

The NASA C-MAPSS FD001 dataset specifically models **high-pressure compressor degradation** — the same failure mode monitored in industrial gas turbines driving LNG liquefaction compressors.

**Sensor parallels:**

| NASA Sensor | Industrial Equivalent |
|---|---|
| Total temperature at HPC outlet | Compressor discharge temperature |
| Total pressure at HPC outlet | Compressor discharge pressure |
| Physical fan speed | Turbine shaft speed (RPM) |
| Physical core speed | Compressor shaft speed (RPM) |
| Bypass ratio | Not directly applicable (turbofan-specific) |
| Bleed enthalpy | Inter-stage cooling / bleed air measurement |
| HPC outlet static pressure | Stage pressure monitoring |

---

## Key Messages for Your Application

1. **"I understand that predictive maintenance is an operations engineering function, not just a data science exercise."** — Your project connects sensor data to maintenance actions, showing you understand the full operational workflow.

2. **"I chose NASA turbofan data because it's mechanically analogous to LNG rotating equipment, not because it was easy."** — Shows domain awareness and deliberate technical choices.

3. **"I built this to be interpretable — XGBoost, not deep learning — because an operator needs to understand why a recommendation was made."** — Demonstrates operations-focused mindset over academic complexity.

4. **"Every output is actionable: a health classification, a priority level, a recommended action, and a timeframe."** — Shows you understand that data must drive decisions.

5. **"I am honest about scope. This is a demonstration of transferable concepts using public data. I am ready to apply these skills to real plant data under mentorship."** — Professional maturity and integrity.

---

## Competency Demonstration Summary

| ExxonMobil Competency | Evidence from This Project |
|---|---|
| **Technical knowledge** | Python, pandas, scikit-learn, XGBoost, Streamlit, sensor data analysis |
| **Analytical thinking** | Feature engineering, degradation modelling, anomaly detection methodology |
| **Problem-solving** | Translating run-to-failure data into RUL predictions and maintenance priorities |
| **Communication** | Dashboard visualisations, documentation, README, project brief |
| **Operational awareness** | Connecting ML outputs to practical maintenance decisions |
| **Integrity** | Honest about data sources, no fabricated claims, clear scope boundaries |
| **Initiative** | Self-directed portfolio project aligned with target role requirements |
| **Continuous learning** | Applied machine learning to mechanical engineering problem domain |

---

**Use this document to prepare for:**
- CV bullet points
- Cover letter content
- Interview answers
- Assessment centre technical discussions

*Referenced by: docs/PROJECT_BLUEPRINT.md, docs/INTERVIEW_PREP.md*