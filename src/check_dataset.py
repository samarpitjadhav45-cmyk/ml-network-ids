"""Day 1 Verification Script: checks installed packages and inspects NSL-KDD."""

import importlib
import sys

from src.config import ATTACK_CATEGORY_MAP, COLUMNS, DATA_DIR, TEST_FILE, TRAIN_FILE

REQUIRED_PACKAGES = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("xgboost", "xgboost"),
    ("tensorflow", "tensorflow"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("joblib", "joblib"),
    ("streamlit", "streamlit"),
    ("jupyter", "jupyter"),
]


def check_packages() -> bool:
    print("=== 1. Environment Check ===")
    print(f"Python: {sys.version.split()[0]}")
    all_ok = True
    for import_name, pip_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pip_name:<15} {ver}")
        except ImportError:
            print(f"  [MISSING] {pip_name:<10} -> run: pip install {pip_name}")
            all_ok = False
    print()
    return all_ok


def check_dataset() -> bool:
    print("=== 2. NSL-KDD Dataset Check ===")
    missing = [p for p in (TRAIN_FILE, TEST_FILE) if not p.exists()]
    if missing:
        print(f"Missing files in: {DATA_DIR}")
        for path in missing:
            print(f"  - {path.name}")
        print("\nTo fix, either:")
        print("  Option A: python -m src.download_dataset")
        print("  Option B: Download KDDTrain+.txt and KDDTest+.txt manually from:")
        print("            https://www.unb.ca/cic/datasets/nsl.html (or a Kaggle NSL-KDD mirror)")
        print(f"            and place them inside: {DATA_DIR}")
        return False

    import pandas as pd

    train_df = pd.read_csv(TRAIN_FILE, names=COLUMNS)
    test_df = pd.read_csv(TEST_FILE, names=COLUMNS)

    print(f"  [OK] KDDTrain+.txt : {train_df.shape[0]:,} rows x {train_df.shape[1]} cols")
    print(f"  [OK] KDDTest+.txt  : {test_df.shape[0]:,} rows x {test_df.shape[1]} cols")
    print(f"  [OK] Combined total: {len(train_df) + len(test_df):,} records, 41 input features")
    print(f"  Missing values     : train={train_df.isna().sum().sum()}, test={test_df.isna().sum().sum()}")
    print(f"  Duplicate rows     : train={train_df.duplicated().sum()}, test={test_df.duplicated().sum()}")

    for name, df in (("KDDTrain+", train_df), ("KDDTest+", test_df)):
        unmapped = set(df["label"].unique()) - set(ATTACK_CATEGORY_MAP.keys())
        if unmapped:
            print(f"  [WARN] Unmapped labels in {name}: {sorted(unmapped)}")

        cats = df["label"].map(ATTACK_CATEGORY_MAP).fillna("Unknown")
        counts = cats.value_counts()
        pcts = (counts / len(df) * 100).round(2)
        print(f"\n  Category distribution ({name}):")
        for cat in counts.index:
            print(f"    {cat:<8}: {counts[cat]:>7,} ({pcts[cat]:>5.2f}%)")

        binary_attack = (df["label"] != "normal").sum()
        print(f"    Binary  : Normal={len(df) - binary_attack:,} | Attack={binary_attack:,}")

    return True


if __name__ == "__main__":
    pkg_ok = check_packages()
    data_ok = check_dataset()
    print("\n=== Summary ===")
    if pkg_ok and data_ok:
        print("Day 1 COMPLETE! Everything is ready for Day 2 (EDA & Preprocessing).")
    else:
        print("Day 1 incomplete — resolve the [MISSING] items above, then re-run.")
        sys.exit(1)
