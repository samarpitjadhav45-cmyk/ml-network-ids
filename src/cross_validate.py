"""5-fold cross-validation of XGBoost on KDDTrain+.

Scaling, encoding and feature selection are refitted inside every fold.
Run:  python -m src.cross_validate
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.config import ATTACK_CATEGORY_MAP, COLUMNS, FEATURE_COLUMNS, OUTPUTS_DIR, TRAIN_FILE
from src.preprocess import build_preprocessor


def main() -> None:
    df = pd.read_csv(TRAIN_FILE, names=COLUMNS)
    X_raw = df[FEATURE_COLUMNS]
    y = (df["label"] != "normal").astype(int).to_numpy()
    category = df["label"].map(ATTACK_CATEGORY_MAP)

    rows = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for number, (train_idx, test_idx) in enumerate(folds.split(X_raw, category), start=1):
        pre = build_preprocessor()
        X_train = pre.fit_transform(X_raw.iloc[train_idx]).astype(np.float32)
        X_test = pre.transform(X_raw.iloc[test_idx]).astype(np.float32)
        y_train, y_test = y[train_idx], y[test_idx]

        selector = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
        top = np.argsort(selector.fit(X_train, y_train).feature_importances_)[::-1][:30]

        model = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="logloss", random_state=42, n_jobs=-1,
        )
        pred = model.fit(X_train[:, top], y_train).predict(X_test[:, top])
        rows.append({
            "fold": str(number),
            "accuracy": 100 * (pred == y_test).mean(),
            "precision": 100 * precision_score(y_test, pred),
            "recall": 100 * recall_score(y_test, pred),
            "f1": 100 * f1_score(y_test, pred),
        })

    table = pd.DataFrame(rows)
    numbers = table.drop(columns="fold")
    table.loc[len(table)] = {"fold": "mean", **numbers.mean()}
    table.loc[len(table)] = {"fold": "std", **numbers.std()}
    table = table.round(3)
    table.to_csv(OUTPUTS_DIR / "cross_validation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
