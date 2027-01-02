"""Days 3 & 4: Feature Selection + Training 4 ML Models (RF, SVM, XGBoost, Keras NN).

All four algorithms are evaluated on the exact same selected features and
untouched KDDTest+ dataset for a fair, apples-to-apples comparison (Slide 6 & 7).
"""

import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.svm import LinearSVC
import tensorflow as tf
from xgboost import XGBClassifier

from src.config import MODELS_DIR, OUTPUTS_DIR
from src.preprocess import META_PATH, PROCESSED_DATA_PATH

TOP_K_FEATURES = 30
SELECTED_FEATURES_PATH = MODELS_DIR / "selected_features.json"
BEST_MODEL_INFO_PATH = MODELS_DIR / "best_model_info.json"
RESULTS_CSV_PATH = OUTPUTS_DIR / "results_summary.csv"
DETAILED_METRICS_PATH = OUTPUTS_DIR / "detailed_metrics.json"
ROC_DATA_PATH = MODELS_DIR / "roc_data.npz"
MULTICLASS_REPORT_PATH = OUTPUTS_DIR / "multiclass_report.csv"


def load_processed():
    data = np.load(PROCESSED_DATA_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return (
        data["X_train"],
        data["X_val"],
        data["X_test"],
        data["y_train_bin"],
        data["y_val_bin"],
        data["y_test_bin"],
        data["y_train_multi"],
        data["y_val_multi"],
        data["y_test_multi"],
        meta,
    )


def select_top_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    top_k: int = TOP_K_FEATURES,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    print(f"=== Stage 3: Feature Selection (Top {top_k} via Random Forest) ===")
    selector_rf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    selector_rf.fit(X_train, y_train)
    importances = selector_rf.feature_importances_
    top_idx = np.argsort(importances)[::-1][:top_k]
    top_names = [feature_names[i] for i in top_idx]
    top_scores = importances[top_idx]

    SELECTED_FEATURES_PATH.write_text(
        json.dumps(
            {
                "top_k": top_k,
                "indices": [int(i) for i in top_idx],
                "names": top_names,
                "importances": [round(float(s), 6) for s in top_scores],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  [OK] Selected {top_k}/{len(feature_names)} features -> {SELECTED_FEATURES_PATH}")
    return top_idx, top_names, top_scores


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "fpr": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def build_keras_nn(input_dim: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    tf.random.set_seed(42)
    np.random.seed(42)

    (
        X_train,
        X_val,
        X_test,
        y_train_bin,
        y_val_bin,
        y_test_bin,
        y_train_multi,
        y_val_multi,
        y_test_multi,
        meta,
    ) = load_processed()

    top_idx, top_names, _ = select_top_features(
        X_train, y_train_bin, meta["feature_names"], top_k=TOP_K_FEATURES
    )

    X_tr = X_train[:, top_idx]
    X_va = X_val[:, top_idx]
    X_te = X_test[:, top_idx]

    results = []
    detailed = {}
    roc_arrays = {}

    # 1. Random Forest
    print("\n=== Training 1/4: Random Forest ===")
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_tr, y_train_bin)
    rf_time = time.perf_counter() - t0
    joblib.dump(rf, MODELS_DIR / "random_forest.joblib")

    rf_val_prob = rf.predict_proba(X_va)[:, 1]
    rf_test_prob = rf.predict_proba(X_te)[:, 1]
    rf_val_m = compute_metrics(y_val_bin, (rf_val_prob >= 0.5).astype(int), rf_val_prob)
    rf_test_m = compute_metrics(y_test_bin, (rf_test_prob >= 0.5).astype(int), rf_test_prob)
    detailed["Random Forest"] = {"train_time_sec": round(rf_time, 2), "val": rf_val_m, "test": rf_test_m}
    fpr, tpr, _ = roc_curve(y_test_bin, rf_test_prob)
    roc_arrays["rf_fpr"], roc_arrays["rf_tpr"] = fpr, tpr
    results.append({"model": "Random Forest", **rf_test_m, "val_accuracy": rf_val_m["accuracy"], "train_time_sec": round(rf_time, 2)})
    print(f"  Test Acc: {rf_test_m['accuracy']*100:.2f}% | Prec: {rf_test_m['precision']*100:.2f}% | Rec: {rf_test_m['recall']*100:.2f}% | F1: {rf_test_m['f1']*100:.2f}% ({rf_time:.1f}s)")

    # 2. SVM (Calibrated LinearSVC — scales cleanly to 100k+ rows on CPU)
    print("\n=== Training 2/4: SVM (Calibrated LinearSVC) ===")
    t0 = time.perf_counter()
    base_svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=42)
    svm = CalibratedClassifierCV(base_svm, cv=3)
    svm.fit(X_tr, y_train_bin)
    svm_time = time.perf_counter() - t0
    joblib.dump(svm, MODELS_DIR / "svm.joblib")

    svm_val_prob = svm.predict_proba(X_va)[:, 1]
    svm_test_prob = svm.predict_proba(X_te)[:, 1]
    svm_val_m = compute_metrics(y_val_bin, (svm_val_prob >= 0.5).astype(int), svm_val_prob)
    svm_test_m = compute_metrics(y_test_bin, (svm_test_prob >= 0.5).astype(int), svm_test_prob)
    detailed["SVM"] = {"train_time_sec": round(svm_time, 2), "val": svm_val_m, "test": svm_test_m}
    fpr, tpr, _ = roc_curve(y_test_bin, svm_test_prob)
    roc_arrays["svm_fpr"], roc_arrays["svm_tpr"] = fpr, tpr
    results.append({"model": "SVM", **svm_test_m, "val_accuracy": svm_val_m["accuracy"], "train_time_sec": round(svm_time, 2)})
    print(f"  Test Acc: {svm_test_m['accuracy']*100:.2f}% | Prec: {svm_test_m['precision']*100:.2f}% | Rec: {svm_test_m['recall']*100:.2f}% | F1: {svm_test_m['f1']*100:.2f}% ({svm_time:.1f}s)")

    # 3. Neural Network (TensorFlow / Keras MLP)
    print("\n=== Training 3/4: Neural Network (Keras MLP) ===")
    t0 = time.perf_counter()
    nn = build_keras_nn(X_tr.shape[1])
    pos = int(y_train_bin.sum())
    neg = len(y_train_bin) - pos
    class_weight = {0: len(y_train_bin) / (2 * neg), 1: len(y_train_bin) / (2 * pos)}
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )
    nn.fit(
        X_tr,
        y_train_bin,
        validation_data=(X_va, y_val_bin),
        epochs=20,
        batch_size=512,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=0,
    )
    nn_time = time.perf_counter() - t0
    nn.save(MODELS_DIR / "neural_network.keras")

    nn_val_prob = nn.predict(X_va, batch_size=1024, verbose=0).ravel()
    nn_test_prob = nn.predict(X_te, batch_size=1024, verbose=0).ravel()
    nn_val_m = compute_metrics(y_val_bin, (nn_val_prob >= 0.5).astype(int), nn_val_prob)
    nn_test_m = compute_metrics(y_test_bin, (nn_test_prob >= 0.5).astype(int), nn_test_prob)
    detailed["Neural Network"] = {"train_time_sec": round(nn_time, 2), "val": nn_val_m, "test": nn_test_m}
    fpr, tpr, _ = roc_curve(y_test_bin, nn_test_prob)
    roc_arrays["nn_fpr"], roc_arrays["nn_tpr"] = fpr, tpr
    results.append({"model": "Neural Network", **nn_test_m, "val_accuracy": nn_val_m["accuracy"], "train_time_sec": round(nn_time, 2)})
    print(f"  Test Acc: {nn_test_m['accuracy']*100:.2f}% | Prec: {nn_test_m['precision']*100:.2f}% | Rec: {nn_test_m['recall']*100:.2f}% | F1: {nn_test_m['f1']*100:.2f}% ({nn_time:.1f}s)")

    # 4. XGBoost
    print("\n=== Training 4/4: XGBoost ===")
    t0 = time.perf_counter()
    scale_pos = float(neg / pos)
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_tr, y_train_bin, eval_set=[(X_va, y_val_bin)], verbose=False)
    xgb_time = time.perf_counter() - t0
    joblib.dump(xgb, MODELS_DIR / "xgboost.joblib")

    xgb_val_prob = xgb.predict_proba(X_va)[:, 1]
    xgb_test_prob = xgb.predict_proba(X_te)[:, 1]
    xgb_val_m = compute_metrics(y_val_bin, (xgb_val_prob >= 0.5).astype(int), xgb_val_prob)
    xgb_test_m = compute_metrics(y_test_bin, (xgb_test_prob >= 0.5).astype(int), xgb_test_prob)
    detailed["XGBoost"] = {"train_time_sec": round(xgb_time, 2), "val": xgb_val_m, "test": xgb_test_m}
    fpr, tpr, _ = roc_curve(y_test_bin, xgb_test_prob)
    roc_arrays["xgb_fpr"], roc_arrays["xgb_tpr"] = fpr, tpr
    results.append({"model": "XGBoost", **xgb_test_m, "val_accuracy": xgb_val_m["accuracy"], "train_time_sec": round(xgb_time, 2)})
    print(f"  Test Acc: {xgb_test_m['accuracy']*100:.2f}% | Prec: {xgb_test_m['precision']*100:.2f}% | Rec: {xgb_test_m['recall']*100:.2f}% | F1: {xgb_test_m['f1']*100:.2f}% ({xgb_time:.1f}s)")

    # Save binary benchmark results (add val_f1 so model selection uses validation data only)
    for row in results:
        row["val_f1"] = detailed[row["model"]]["val"]["f1"]
    results_df = pd.DataFrame(results).sort_values("val_f1", ascending=False).reset_index(drop=True)
    results_df.to_csv(RESULTS_CSV_PATH, index=False)
    DETAILED_METRICS_PATH.write_text(json.dumps(detailed, indent=2), encoding="utf-8")
    np.savez_compressed(ROC_DATA_PATH, **roc_arrays)

    # Identify best model using VALIDATION F1 only (KDDTest+ stays strictly for final reporting)
    best_name = results_df.iloc[0]["model"]
    best_file_map = {
        "Random Forest": "random_forest.joblib",
        "SVM": "svm.joblib",
        "XGBoost": "xgboost.joblib",
        "Neural Network": "neural_network.keras",
    }
    best_info = {
        "best_model_name": best_name,
        "best_model_file": best_file_map[best_name],
        "selected_on": "validation_f1",
        "test_metrics": detailed[best_name]["test"],
        "val_metrics": detailed[best_name]["val"],
        "top_k_features": TOP_K_FEATURES,
    }
    BEST_MODEL_INFO_PATH.write_text(json.dumps(best_info, indent=2), encoding="utf-8")

    # Bonus: Multi-class (5 categories) XGBoost report for viva depth
    print("\n=== Bonus: Multi-Class (5-Category) XGBoost Evaluation ===")
    xgb_multi = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        early_stopping_rounds=15,
        random_state=42,
        n_jobs=-1,
    )
    xgb_multi.fit(X_tr, y_train_multi, eval_set=[(X_va, y_val_multi)], verbose=False)
    joblib.dump(xgb_multi, MODELS_DIR / "xgboost_multiclass.joblib")
    y_multi_pred = xgb_multi.predict(X_te)
    report_dict = classification_report(
        y_test_multi,
        y_multi_pred,
        target_names=meta["multi_classes"],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).T.round(4)
    report_df.to_csv(MULTICLASS_REPORT_PATH)
    print(report_df.to_string())

    print("\n=== Final Test Set Comparison (KDDTest+ — Untouched) ===")
    print(results_df[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "fp", "fn", "val_accuracy"]].to_string(index=False))
    print(f"\n[BEST MODEL] {best_name} (F1={results_df.iloc[0]['f1']*100:.2f}%, Acc={results_df.iloc[0]['accuracy']*100:.2f}%)")
    print(f"[OK] Saved summary -> {RESULTS_CSV_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
