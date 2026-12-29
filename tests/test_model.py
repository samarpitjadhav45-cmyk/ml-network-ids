import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.baseline_rules import rule_flags
from src.config import COLUMNS, FEATURE_COLUMNS, MODELS_DIR, TEST_FILE
from src.explain import explain


def load():
    df = pd.read_csv(TEST_FILE, names=COLUMNS, nrows=20)
    pre = joblib.load(MODELS_DIR / "preprocessor.joblib")
    selected = json.loads((MODELS_DIR / "selected_features.json").read_text())
    model = joblib.load(MODELS_DIR / "xgboost.joblib")
    X = pre.transform(df[FEATURE_COLUMNS]).astype(np.float32)[:, selected["indices"]]
    return df, model, selected["names"], X


def test_probabilities_are_valid():
    _, model, _, X = load()
    prob = model.predict_proba(X)[:, 1]
    assert ((prob >= 0) & (prob <= 1)).all()


def test_explanation_has_five_known_features():
    _, model, names, X = load()
    table = explain(model, X[0], names)
    assert len(table) == 5
    assert set(table["feature"]) <= {n.split("__", 1)[-1] for n in names}


def test_contributions_match_the_prediction():
    _, model, _, X = load()
    values = model.get_booster().predict(
        xgb.DMatrix(X), pred_contribs=True, iteration_range=(0, model.best_iteration + 1)
    )
    prob = 1 / (1 + np.exp(-values.sum(axis=1)))
    assert np.allclose(prob, model.predict_proba(X)[:, 1], atol=1e-4)


def test_rules_flag_a_syn_flood():
    df, *_ = load()
    row = df.iloc[[0]].copy()
    row["serror_rate"], row["count"] = 1.0, 200
    assert rule_flags(row)[0]


def test_every_attack_category_has_a_tactic():
    from src.mitre import tactic_for

    for category in ("DoS", "Probe", "R2L", "U2R"):
        assert tactic_for(category) != "Unknown"
    assert tactic_for("Normal") == "Unknown"


def test_anomaly_detector_loads_and_scores():
    *_, X = load()
    saved = joblib.load(MODELS_DIR / "isolation_forest.joblib")
    assert len(saved["model"].score_samples(X)) == len(X)
