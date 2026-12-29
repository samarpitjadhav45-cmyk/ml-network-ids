"""Second detector: Isolation Forest trained on NORMAL traffic only.

Idea (not code) taken from AiSOC's use of an Isolation Forest for anomaly
scoring: https://github.com/beenuar/AiSOC
An alert is raised if XGBoost OR the Isolation Forest flags the flow.
Run:  python -m src.anomaly
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.config import COLUMNS, MODELS_DIR, OUTPUTS_DIR, TEST_FILE, TRAIN_FILE

XGB_THRESHOLD = 0.05
ANOMALY_FALSE_ALARM = 1.0  # percent of NORMAL validation flows the forest may flag


def main() -> None:
    data = np.load(MODELS_DIR / "nsl_kdd_processed.npz")
    idx = json.loads((MODELS_DIR / "selected_features.json").read_text(encoding="utf-8"))["indices"]
    xgboost_model = joblib.load(MODELS_DIR / "xgboost.joblib")
    X_train, X_val, X_test = (data[f"X_{s}"][:, idx] for s in ("train", "val", "test"))
    y_train, y_val, y_test = (data[f"y_{s}_bin"] for s in ("train", "val", "test"))

    forest = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1)
    forest.fit(X_train[y_train == 0])
    # Cut-off comes from validation data, never from the test set
    cutoff = np.percentile(forest.score_samples(X_val[y_val == 0]), ANOMALY_FALSE_ALARM)
    joblib.dump({"model": forest, "cutoff": float(cutoff)}, MODELS_DIR / "isolation_forest.joblib")

    by_xgb = xgboost_model.predict_proba(X_test)[:, 1] >= XGB_THRESHOLD
    by_forest = forest.score_samples(X_test) < cutoff

    test_labels = pd.read_csv(TEST_FILE, names=COLUMNS)["label"]
    seen = set(pd.read_csv(TRAIN_FILE, names=COLUMNS)["label"])
    unseen = (~test_labels.isin(seen)).to_numpy() & (y_test == 1)

    rows = []
    for name, flag in (("XGBoost only", by_xgb), ("Isolation Forest only", by_forest), ("Either one", by_xgb | by_forest)):
        rows.append({
            "method": name,
            "recall_percent": round(100 * flag[y_test == 1].mean(), 2),
            "unseen_recall_percent": round(100 * flag[unseen].mean(), 2),
            "false_alarm_percent": round(100 * flag[y_test == 0].mean(), 2),
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS_DIR / "anomaly_comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
