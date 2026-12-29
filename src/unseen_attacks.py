"""Recall on attack types seen in training vs never seen (KDDTest+).

Run from the project folder:  python -m src.unseen_attacks
"""

import json

import joblib
import numpy as np
import pandas as pd

from src.config import COLUMNS, FEATURE_COLUMNS, MODELS_DIR, OUTPUTS_DIR, TEST_FILE, TRAIN_FILE

THRESHOLD = 0.50


def main() -> None:
    train_df = pd.read_csv(TRAIN_FILE, names=COLUMNS)
    test_df = pd.read_csv(TEST_FILE, names=COLUMNS)

    # Reuse the saved preprocessor, feature list and model. Nothing is retrained.
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    selected = json.loads((MODELS_DIR / "selected_features.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / "xgboost.joblib")

    X = preprocessor.transform(test_df[FEATURE_COLUMNS]).astype(np.float32)
    test_df["flagged"] = model.predict_proba(X[:, selected["indices"]])[:, 1] >= THRESHOLD

    attacks = test_df[test_df["label"] != "normal"].copy()
    attacks["group"] = np.where(attacks["label"].isin(set(train_df["label"])), "seen", "unseen")

    per_type = (
        attacks.groupby(["group", "label"])["flagged"]
        .agg(total="size", detected="sum")
        .reset_index()
    )
    summary = per_type.groupby("group")[["total", "detected"]].sum()
    summary["types"] = per_type.groupby("group").size()
    for table in (per_type, summary):
        table["missed"] = table["total"] - table["detected"]
        table["recall_percent"] = (100 * table["detected"] / table["total"]).round(2)

    per_type = per_type.sort_values(["group", "total"], ascending=[True, False])
    per_type.to_csv(OUTPUTS_DIR / "unseen_attack_recall.csv", index=False)

    print(summary.to_string())
    print()
    print(per_type.to_string(index=False))


if __name__ == "__main__":
    main()
