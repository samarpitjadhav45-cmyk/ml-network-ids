"""A small hand-written rule-based detector, compared with XGBoost.

The rules are simple illustrations, NOT a real IDS such as Snort.
Run:  python -m src.baseline_rules
"""

import json

import joblib
import numpy as np
import pandas as pd

from src.config import COLUMNS, FEATURE_COLUMNS, MODELS_DIR, OUTPUTS_DIR, TEST_FILE

THRESHOLDS = (0.50, 0.05)


def rule_flags(df: pd.DataFrame) -> np.ndarray:
    syn_flood = (df["serror_rate"] > 0.5) & (df["count"] > 20)
    rejected_scan = (df["rerror_rate"] > 0.5) & (df["count"] > 20)
    ping_flood = (df["protocol_type"] == "icmp") & (df["src_bytes"] >= 500) & (df["count"] > 20)
    login_guessing = df["num_failed_logins"] > 0
    root_activity = (df["root_shell"] > 0) | (df["num_compromised"] > 0)
    fragments = df["wrong_fragment"] > 0
    return (syn_flood | rejected_scan | ping_flood | login_guessing | root_activity | fragments).to_numpy()


def score(name: str, y: np.ndarray, flagged: np.ndarray) -> dict:
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    return {
        "method": name,
        "recall_percent": round(100 * tp / (tp + fn), 2),
        "precision_percent": round(100 * tp / (tp + fp), 2),
        "false_alarm_percent": round(100 * fp / int((y == 0).sum()), 2),
        "missed": fn,
        "false_alarms": fp,
    }


def main() -> None:
    df = pd.read_csv(TEST_FILE, names=COLUMNS)
    y = (df["label"] != "normal").astype(int).to_numpy()
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    selected = json.loads((MODELS_DIR / "selected_features.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / "xgboost.joblib")
    X = preprocessor.transform(df[FEATURE_COLUMNS]).astype(np.float32)[:, selected["indices"]]
    prob = model.predict_proba(X)[:, 1]

    rows = [score("Hand-written rules", y, rule_flags(df))]
    rows += [score(f"XGBoost (threshold {t:.2f})", y, prob >= t) for t in THRESHOLDS]
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS_DIR / "baseline_comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
