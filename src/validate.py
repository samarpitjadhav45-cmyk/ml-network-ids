"""Check an uploaded traffic file before it reaches the model."""

import numpy as np
import pandas as pd

from src.config import CATEGORICAL_COLUMNS, COLUMNS, FEATURE_COLUMNS

NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]


def load_flows(file) -> pd.DataFrame:
    """Return a clean table of flows, or raise ValueError with a readable message.

    Accepts a file with a header row, or a headerless file with 41 columns
    (features), 42 (+ label) or 43 (+ difficulty level).
    """
    try:
        df = pd.read_csv(file, header=None, dtype=str, skipinitialspace=True)
    except pd.errors.EmptyDataError:
        raise ValueError("The file is empty.")
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise ValueError("The file is not a readable comma-separated text file.")

    first_row = [str(v).strip() for v in df.iloc[0]]
    if "protocol_type" in first_row:  # header row present
        df.columns = first_row
        df = df.iloc[1:].reset_index(drop=True)
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing {len(missing)} column(s): {', '.join(missing[:5])}")
        if df.columns.duplicated().any():
            raise ValueError("The header has repeated column names.")
    else:
        if df.shape[1] not in (41, 42, 43):
            raise ValueError(f"Expected 41, 42 or 43 columns, but found {df.shape[1]}.")
        df.columns = COLUMNS[: df.shape[1]]

    if df.empty:
        raise ValueError("The file has a header but no data rows.")

    for col in FEATURE_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' has empty values (data row {_first_row(df[col].isna())}).")

    for col in NUMERIC_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce")
        bad = ~np.isfinite(values) | (values < 0)
        if bad.any():
            raise ValueError(
                f"Column '{col}' must hold numbers of 0 or more (data row {_first_row(bad)})."
            )
        df[col] = values

    return df


def _first_row(mask: pd.Series) -> int:
    return int(np.argmax(mask.to_numpy())) + 1
