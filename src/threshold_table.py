"""Choose the alert threshold on validation data, then report its effect on KDDTest+.

Run from the project folder:  python -m src.threshold_table
"""

import json

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, OUTPUTS_DIR

THRESHOLDS = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90]
MAX_VAL_FALSE_ALARM = 1.0  # percent of normal validation flows we accept as false alarms


def rates(y, prob, threshold):
    flagged = prob >= threshold
    recall = 100 * flagged[y == 1].mean()
    false_alarm = 100 * flagged[y == 0].mean()
    return recall, false_alarm, int((~flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())


def main() -> None:
    data = np.load(MODELS_DIR / "nsl_kdd_processed.npz")
    selected = json.loads((MODELS_DIR / "selected_features.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / "xgboost.joblib")

    probs = {s: model.predict_proba(data[f"X_{s}"][:, selected["indices"]])[:, 1] for s in ("val", "test")}

    rows = []
    for t in THRESHOLDS:
        row = {"threshold": t}
        for split in ("val", "test"):
            recall, false_alarm, missed, alarms = rates(data[f"y_{split}_bin"], probs[split], t)
            row[f"{split}_recall"] = round(recall, 2)
            row[f"{split}_false_alarm"] = round(false_alarm, 2)
            row[f"{split}_missed"] = missed
            row[f"{split}_false_alarms_count"] = alarms
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS_DIR / "threshold_table.csv", index=False)
    print(table.to_string(index=False))

    # Selection uses validation columns only
    allowed = table[table["val_false_alarm"] <= MAX_VAL_FALSE_ALARM]
    best = allowed.sort_values(["val_recall", "threshold"], ascending=[False, False]).iloc[0]
    print(f"\nChosen on validation: threshold {best['threshold']:.2f}")


if __name__ == "__main__":
    main()
