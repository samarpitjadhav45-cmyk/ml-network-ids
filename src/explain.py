"""Which features pushed XGBoost towards ATTACK or NORMAL for one flow."""

import numpy as np
import pandas as pd
import xgboost as xgb


def explain(model, row: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Return the 5 strongest feature effects (XGBoost's built-in contributions).

    A positive effect pushes towards ATTACK, a negative one towards NORMAL.
    """
    booster = model.get_booster()
    best = getattr(model, "best_iteration", None)
    used = (0, best + 1) if best is not None else (0, 0)
    values = booster.predict(xgb.DMatrix(row.reshape(1, -1)), pred_contribs=True, iteration_range=used)[0]
    table = pd.DataFrame({"feature": [n.split("__", 1)[-1] for n in names], "effect": values[:-1]})
    order = table["effect"].abs().sort_values(ascending=False).index
    return table.loc[order].head(5).reset_index(drop=True)
