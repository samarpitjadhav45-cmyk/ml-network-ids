<div align="center">

# ML-Based Network Threat / Intrusion Detection System

An end-to-end **network intrusion detection pipeline** and **interactive SOC triage dashboard** built on **NSL-KDD**, combining **XGBoost**, an unsupervised **Isolation Forest** anomaly detector, per-alert feature explanations, **MITRE ATT&CK** tactic tagging, and automated tests.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://ml-network-ids-dm2drlav3fhnryng7hi2z6.streamlit.app)
[![Tests](https://github.com/samarpitjadhav45-cmyk/ml-network-ids/actions/workflows/tests.yml/badge.svg)](https://github.com/samarpitjadhav45-cmyk/ml-network-ids/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.5-006600?logo=xgboost&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-SOC%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)

</div>

---

## Key Highlights

- **Works out of the box from a fresh clone:** Ships the lightweight trained app models (`~4.3 MB`), `KDDTest+` sample dataset (`3.4 MB`), and all evaluation CSVs (`outputs/*.csv`) so the dashboard and all **19 tests** run immediately without retraining.
- **Honest, leak-free evaluation:** `StandardScaler`, `OneHotEncoder`, and Top-30 Random Forest feature selection are fitted **strictly on `X_train`**. Model selection uses **validation F1** (`XGBoost: 0.9988`), keeping `KDDTest+` untouched for final reporting.
- **Hybrid detection (supervised + unsupervised):** Pairing XGBoost (threshold `0.05`, chosen on validation data) with an **Isolation Forest** trained on normal traffic boosts overall recall to **`73.69%`** and unseen-attack recall from **`30.24%` → `58.27%`**.
- **Analyst-ready SOC dashboard:** Dark-navy Streamlit UI with KPI cards, 4 interactive Plotly charts, severity badges, probability progress bars, multi-column filtering, **top-5 feature explanations** (*Why was this flagged?*), approximate **MITRE ATT&CK** tactic labels, input validation, and CSV export.

---

## Architecture

```mermaid
flowchart LR
    A["NSL-KDD / Uploaded CSV"] --> B["Input Validation<br/>(src/validate.py)"]
    B --> C["Preprocessing<br/>(StandardScaler + OHE)<br/>41 → 122 features"]
    C --> D["Feature Selection<br/>Top 30 (RF Importance)"]
    D --> E["XGBoost Classifier<br/>(threshold 0.05 / 0.50)"]
    D --> F["Isolation Forest<br/>(normal-only anomaly score)"]
    E --> G["OR Fusion + 5-Class Category<br/>+ MITRE ATT&CK Tactic"]
    F --> G
    G --> H["Streamlit SOC Dashboard<br/>Charts · Alerts Log · Explain · CSV"]
```

---

## Quickstart (Run Locally in 3 Commands)

> The repository includes the lightweight app models, `KDDTest+.txt`, and result CSVs — **no retraining needed** to launch the dashboard or run tests.

```bash
git clone https://github.com/samarpitjadhav45-cmyk/ml-network-ids.git
cd ml-network-ids

# Create a virtual environment and install lightweight app dependencies
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt pytest

# Verify tests & launch the SOC dashboard
python -m pytest tests -v
streamlit run app.py
```

### Deploy Free on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Select **`samarpitjadhav45-cmyk/ml-network-ids`**, branch **`main`**, main file **`app.py`**.
3. Under **Advanced settings**, choose **Python 3.12**, then deploy. It installs the lightweight `requirements.txt`.

---

## Reproducing the Full Training Pipeline

To download the full `KDDTrain+.txt` dataset and retrain all 4 supervised models, the 5-class classifier, and the Isolation Forest from scratch:

```bash
pip install -r requirements-train.txt

python -m src.check_dataset      # Verify dependencies and dataset files
python -m src.download_dataset   # Download KDDTrain+.txt & KDDTest+.txt
python -m src.eda                # Generate class distribution charts & summary CSV
python -m src.preprocess         # Leak-free split (80/20 train/val) + scaling/OHE
python -m src.train_models       # Top-30 selection + RF, SVM, Keras MLP, XGBoost & 5-class XGB
python -m src.anomaly            # Train Isolation Forest on normal traffic
python -m src.evaluate           # Generate dark-theme benchmark charts
```

Additional evaluation & diagnostic scripts:

```bash
python -m src.unseen_attacks     # Recall on seen vs. unseen attack types (threshold 0.50)
python -m src.threshold_table    # Threshold selection on validation data (≤1% val FA)
python -m src.baseline_rules     # Simple illustrative rule baseline vs. XGBoost
python -m src.cross_validate     # 5-fold cross-validation on KDDTrain+
python -m src.speed_test         # Local inference throughput benchmark
```

---

## Results on Untouched `KDDTest+` (`n = 22,544`)

### 1. Four-Model Benchmark (Threshold `0.50`)

Models were trained on the same 30 selected features and ranked by **validation F1** (`KDDTest+` kept strictly untouched for final reporting):

| Model | Test Acc | Precision | Recall | Test F1 | ROC-AUC | Val F1 | FP | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** *(selected)* | **77.94%** | **96.82%** | **63.33%** | **76.57%** | **0.9647** | **0.9988** | **267** | **4,706** |
| Neural Network (Keras MLP) | 76.70% | 95.50% | 62.00% | 75.18% | 0.9342 | 0.9933 | 375 | 4,877 |
| Random Forest | 76.10% | 96.63% | 60.11% | 74.12% | 0.9550 | 0.9986 | 269 | 5,119 |
| SVM (Calibrated LinearSVC) | 71.16% | 90.36% | 55.22% | 68.55% | 0.8627 | 0.9666 | 756 | 5,746 |

*5-fold cross-validation on `KDDTrain+`: mean F1 **`99.88%`** (`std 0.03%`). Validation/CV scores are much higher than `KDDTest+` because `KDDTest+` contains 17 unseen attack types and a large shift toward rare R2L attacks.*

<p align="center">
  <img src="outputs/model_comparison.png" width="58%" alt="Model performance comparison on KDDTest+"/>
  <img src="outputs/confusion_matrix.png" width="38%" alt="XGBoost confusion matrix on KDDTest+"/>
</p>

### 2. Seen vs. Unseen Attacks, Threshold Tuning & Anomaly Fusion

| Method (`KDDTest+`) | Overall Recall | Unseen-Type Recall | Precision | False Alarms |
| :--- | ---: | ---: | ---: | ---: |
| Hand-written rules *(illustration)* | 56.71% | — | 98.67% | **1.01%** (98) |
| XGBoost only (threshold `0.50`) | 63.33% | 30.24% | 96.82% | 2.75% (267) |
| XGBoost only (threshold `0.05`, val-chosen) | 71.82% | 52.00% | 96.65% | 3.28% (319) |
| Isolation Forest only | 59.11% | 40.29% | — | 1.97% |
| **XGBoost (`0.05`) OR Isolation Forest** | **73.69%** | **58.27%** | — | **3.40%** |

- At threshold `0.50`, XGBoost caught **`76.99%`** (`6,993 / 9,083`) of attack types seen in training vs. **`30.24%`** (`1,134 / 3,750`) of the 17 unseen types. Almost all seen misses came from two rare classes: `guess_passwd` (`0 / 1,231`) and `warezmaster` (`144 / 944`).
- Lowering the threshold from `0.50` → `0.05` (chosen on validation data only for highest recall with `≤ 1%` val false alarms) caught **`1,090` more attacks** for **`52` extra false alarms**.

### 3. Five-Class Category Breakdown (XGBoost, `KDDTest+`)

| Category | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Normal | 0.6697 | 0.9731 | 0.7934 | 9,711 |
| DoS | 0.9640 | 0.8339 | 0.8942 | 7,458 |
| Probe | 0.8200 | 0.6192 | 0.7056 | 2,421 |
| **R2L** *(rare in train: 0.79%)* | 0.9795 | **0.0495** | **0.0943** | 2,887 |
| **U2R** *(rare in train: 0.04%)* | 0.6250 | **0.0746** | **0.1333** | 67 |

Overall 5-class accuracy: **`76.81%`** (macro F1: `0.5242`, weighted F1: `0.7258`).

<p align="center">
  <img src="outputs/roc_curves.png" width="49%" alt="ROC curves across all 4 models"/>
  <img src="outputs/feature_importance.png" width="49%" alt="Top 15 network traffic features"/>
</p>

<p align="center">
  <img src="outputs/class_distribution.png" width="68%" alt="NSL-KDD class distribution"/>
</p>

---

## Project Structure

```text
ml-network-ids/
├── .github/workflows/tests.yml   # GitHub Actions CI running pytest on every push
├── .streamlit/config.toml        # Dark-navy SOC theme configuration
├── data/KDDTest+.txt             # Test dataset included for instant demo & CI tests
├── models/                       # Lightweight app models (~4.3 MB) & metadata JSONs
├── notebooks/                    # Exploratory & modeling Jupyter notebooks
├── outputs/                      # Benchmark CSV tables & dark-theme PNG charts
├── src/
│   ├── anomaly.py                # Isolation Forest trainer & hybrid evaluator
│   ├── baseline_rules.py         # Illustrative rule-based baseline
│   ├── config.py                 # Feature names & attack category map
│   ├── cross_validate.py         # 5-fold CV on KDDTrain+
│   ├── download_dataset.py       # Fetches NSL-KDD files
│   ├── eda.py                    # Dataset summary & class distribution charts
│   ├── evaluate.py               # Generates comparison, CM, ROC & feature charts
│   ├── explain.py                # Per-alert top-5 XGBoost feature contributions
│   ├── mitre.py                  # Approximate MITRE ATT&CK tactic mapping
│   ├── preprocess.py             # Leak-free split, scaling & one-hot encoding
│   ├── speed_test.py             # Local inference throughput benchmark
│   ├── threshold_table.py        # Validation-based threshold selection
│   ├── train_models.py           # Feature selection + 4 models + 5-class XGBoost
│   ├── ui_charts.py              # Reusable Plotly charts for the SOC dashboard
│   ├── unseen_attacks.py         # Seen vs. unseen attack recall breakdown
│   └── validate.py               # CSV/TXT schema & numeric validation
├── tests/                        # 19 automated pytest checks
├── app.py                        # Streamlit SOC dashboard
├── requirements.txt              # Dashboard and CI dependencies (no TensorFlow)
└── requirements-train.txt        # Full training dependencies
```

---

## Limitations

- **Unseen & rare attacks:** Even with threshold `0.05` + Isolation Forest, ~`26%` of test attacks and ~`42%` of attack records from unseen types are still missed. **R2L** and **U2R** recall remain very low due to extreme class imbalance in `KDDTrain+`.
- **False alarms vs. rules:** XGBoost catches more attacks than the simple illustrative rules, at the cost of more false alarms (`2.75%–3.28%` vs. `1.01%`).
- **Validation vs. test shift:** At threshold `0.05`, false alarms were `0.39%` on validation vs. `3.28%` on `KDDTest+` because the test set contains harder, unfamiliar traffic.
- **Dataset & scope:** NSL-KDD is an older benchmark dataset, and the dashboard scores uploaded or sampled CSV files rather than live packet captures. The hand-written rules are a simple illustration, not a production IDS.

## Reference & Credits

- Dataset: [NSL-KDD (UNB CIC)](https://www.unb.ca/cic/datasets/nsl.html)
- The concept of combining an **Isolation Forest** anomaly score with **MITRE ATT&CK** tagging was inspired by [AiSOC](https://github.com/beenuar/AiSOC) (no AiSOC code was copied).
