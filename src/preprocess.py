"""Day 2: Leak-free Preprocessing Pipeline for NSL-KDD.

Stages:
1. Load KDDTrain+.txt and KDDTest+.txt
2. Drop difficulty_level, map labels to binary (0=Normal, 1=Attack) and 5 categories
3. Stratified 80/20 split of KDDTrain+ into train and validation sets
   (KDDTest+ remains completely untouched to evaluate zero-day generalization!)
4. Fit ColumnTransformer (OneHotEncoder + StandardScaler) ONLY on X_train
5. Save fitted preprocessor (models/preprocessor.joblib) and processed arrays
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ATTACK_CATEGORY_MAP,
    CATEGORICAL_COLUMNS,
    COLUMNS,
    FEATURE_COLUMNS,
    MODELS_DIR,
    TEST_FILE,
    TRAIN_FILE,
)

MULTI_CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
CLASS_TO_IDX = {name: i for i, name in enumerate(MULTI_CLASSES)}
NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
PROCESSED_DATA_PATH = MODELS_DIR / "nsl_kdd_processed.npz"
META_PATH = MODELS_DIR / "preprocess_meta.json"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
    )


def prepare_data(val_size: float = 0.20, random_state: int = 42) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_FILE, names=COLUMNS)
    test_df = pd.read_csv(TEST_FILE, names=COLUMNS)

    # Targets
    train_cat = train_df["label"].map(ATTACK_CATEGORY_MAP)
    test_cat = test_df["label"].map(ATTACK_CATEGORY_MAP)

    if train_cat.isna().any() or test_cat.isna().any():
        raise ValueError("Found unmapped attack labels! Run src.check_dataset first.")

    X_full_train = train_df[FEATURE_COLUMNS].copy()
    y_full_bin = (train_df["label"] != "normal").astype(np.int32).to_numpy()
    y_full_multi = train_cat.map(CLASS_TO_IDX).astype(np.int32).to_numpy()

    X_test_raw = test_df[FEATURE_COLUMNS].copy()
    y_test_bin = (test_df["label"] != "normal").astype(np.int32).to_numpy()
    y_test_multi = test_cat.map(CLASS_TO_IDX).astype(np.int32).to_numpy()

    # Stratified split on multi-class category keeps rare U2R/R2L balanced across train/val
    (
        X_train_raw,
        X_val_raw,
        y_train_bin,
        y_val_bin,
        y_train_multi,
        y_val_multi,
    ) = train_test_split(
        X_full_train,
        y_full_bin,
        y_full_multi,
        test_size=val_size,
        random_state=random_state,
        stratify=y_full_multi,
    )

    # Fit ONLY on training data to prevent data leakage
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_val = preprocessor.transform(X_val_raw).astype(np.float32)
    X_test = preprocessor.transform(X_test_raw).astype(np.float32)

    feature_names = list(preprocessor.get_feature_names_out())

    # Save artifacts
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    np.savez_compressed(
        PROCESSED_DATA_PATH,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train_bin=y_train_bin,
        y_val_bin=y_val_bin,
        y_test_bin=y_test_bin,
        y_train_multi=y_train_multi,
        y_val_multi=y_val_multi,
        y_test_multi=y_test_multi,
    )

    meta = {
        "split_strategy": "Official NSL-KDD split (KDDTrain+ stratified 80/20 train/val, KDDTest+ untouched)",
        "raw_features": len(FEATURE_COLUMNS),
        "numeric_features": len(NUMERIC_COLUMNS),
        "categorical_features": CATEGORICAL_COLUMNS,
        "encoded_features": len(feature_names),
        "feature_names": feature_names,
        "train_rows": int(X_train.shape[0]),
        "val_rows": int(X_val.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "multi_classes": MULTI_CLASSES,
        "val_size": val_size,
        "random_state": random_state,
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=== Preprocessing Complete ===")
    print(f"  Raw features     : {len(FEATURE_COLUMNS)} ({len(NUMERIC_COLUMNS)} numeric, {len(CATEGORICAL_COLUMNS)} categorical)")
    print(f"  Encoded features : {len(feature_names)} (StandardScaler + OneHotEncoder)")
    print(f"  X_train shape    : {X_train.shape} | Attacks: {int(y_train_bin.sum()):,} ({y_train_bin.mean()*100:.2f}%)")
    print(f"  X_val shape      : {X_val.shape} | Attacks: {int(y_val_bin.sum()):,} ({y_val_bin.mean()*100:.2f}%)")
    print(f"  X_test shape     : {X_test.shape} | Attacks: {int(y_test_bin.sum()):,} ({y_test_bin.mean()*100:.2f}%)")
    print(f"  Saved preprocessor -> {PREPROCESSOR_PATH}")
    print(f"  Saved arrays       -> {PROCESSED_DATA_PATH}")
    print(f"  Saved metadata     -> {META_PATH}")


if __name__ == "__main__":
    prepare_data()
