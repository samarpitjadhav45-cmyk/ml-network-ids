"""Time preprocessing + prediction on all KDDTest+ flows.

Run:  python -m src.speed_test
"""

import json
import platform
import time

import joblib
import numpy as np
import pandas as pd

from src.config import COLUMNS, FEATURE_COLUMNS, MODELS_DIR, OUTPUTS_DIR, TEST_FILE


def main() -> None:
    df = pd.read_csv(TEST_FILE, names=COLUMNS)
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    selected = json.loads((MODELS_DIR / "selected_features.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / "xgboost.joblib")

    times = []
    for _ in range(5):
        start = time.perf_counter()
        X = preprocessor.transform(df[FEATURE_COLUMNS]).astype(np.float32)
        model.predict_proba(X[:, selected["indices"]])
        times.append(time.perf_counter() - start)

    seconds = float(np.median(times))
    result = {
        "flows": len(df),
        "median_seconds": round(seconds, 4),
        "flows_per_second": int(len(df) / seconds),
        "machine": platform.platform(),
    }
    (OUTPUTS_DIR / "speed_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
