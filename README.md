# ML-Based Network Threat / Intrusion Detection System

Final Year Diploma Project — Complete End-to-End Implementation (NSL-KDD).

## Tech Stack
- **Language:** Python 3.12
- **Data:** Pandas, NumPy
- **Models:** Random Forest, SVM (Calibrated LinearSVC), Neural Network (TensorFlow/Keras MLP), XGBoost
- **Visualization:** Matplotlib, Seaborn
- **Notebooks:** Jupyter (VS Code ready)
- **Alert & Response Layer:** Streamlit Dashboard (`app.py`)

## Folder Structure
```text
ml-ids-project/
├── data/                    # KDDTrain+.txt, KDDTest+.txt (NSL-KDD)
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb
│   └── 02_modeling_and_evaluation.ipynb
├── src/
│   ├── config.py            # Paths, 41 features, attack category map
│   ├── download_dataset.py  # Fetch NSL-KDD files
│   ├── check_dataset.py     # Day 1 environment & dataset verifier
│   ├── eda.py               # Day 2 Slide-5 charts & summary CSV
│   ├── preprocess.py        # Day 2 leak-free scaler/encoder & splits
│   ├── train_models.py      # Days 3–4 feature selection + 4 models + bonus 5-class XGB
│   └── evaluate.py          # Day 5 Slide-7 charts (comparison, CM, ROC, features)
├── models/                  # Saved preprocessors & trained models
├── outputs/                 # Slide-ready dark-theme PNG charts & CSV metrics
├── app.py                   # Day 6 Streamlit Alert & Response Layer
└── requirements.txt
```

## Run the Full Pipeline in VS Code Terminal
```powershell
# 1. Verify environment & NSL-KDD dataset
python -m src.check_dataset

# 2. EDA & Preprocessing (Slide 5 charts + leak-free split)
python -m src.eda
python -m src.preprocess

# 3. Feature Selection & Train all 4 Models (+ 5-class bonus)
python -m src.train_models

# 4. Generate Slide-7 Dark-Theme Charts
python -m src.evaluate

# 5. Launch Live Alert & Response Dashboard
streamlit run app.py
```

## Extra checks
```powershell
python -m src.unseen_attacks     # recall on seen vs unseen attack types (threshold 0.50)
python -m src.threshold_table    # threshold chosen on validation data
python -m src.baseline_rules     # hand-written rules vs XGBoost
python -m src.cross_validate     # 5-fold cross-validation on KDDTrain+
python -m src.speed_test         # prediction speed on your machine
python -m pytest tests           # automated tests
```

## Results on KDDTest+ (XGBoost)
| Method | Recall | Precision | False alarms |
|---|---|---|---|
| Hand-written rules | 56.71% | 98.67% | 1.01% |
| XGBoost, threshold 0.50 | 63.33% | 96.82% | 2.75% |
| XGBoost, threshold 0.05 | 71.82% | 96.65% | 3.28% |

- Unseen attack types: 30.24% recall at 0.50, 52.00% at 0.05.
- 5-fold cross-validation on KDDTrain+: F1 99.88% (std 0.03). This is much higher than on KDDTest+.

## Limitations
- Many attacks are still missed, especially R2L and U2R.
- XGBoost raises more false alarms than the simple rules.
- The best model was chosen using test F1; validation data would be the correct choice.
- NSL-KDD is old. There is no live packet capture.
- The rules are simple illustrations, not a real IDS.

## Anomaly detector and ATT&CK tactics
`python -m src.anomaly` trains an Isolation Forest on normal traffic. On KDDTest+ (XGBoost threshold 0.05):

| Method | Recall | Unseen-type recall | False alarms |
|---|---|---|---|
| XGBoost only | 71.82% | 52.00% | 3.28% |
| Either XGBoost or Isolation Forest | 73.69% | 58.27% | 3.40% |

Alerts also show an approximate MITRE ATT&CK tactic for the predicted category.

## Reference
The idea of adding an Isolation Forest anomaly score and ATT&CK tagging came from
[AiSOC](https://github.com/beenuar/AiSOC) (AGPL-3.0). No AiSOC code is copied into this project.
