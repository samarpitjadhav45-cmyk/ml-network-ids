"""Day 5: Generate slide-ready dark-theme charts matching your PDF deck."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import OUTPUTS_DIR
from src.train_models import (
    BEST_MODEL_INFO_PATH,
    DETAILED_METRICS_PATH,
    RESULTS_CSV_PATH,
    ROC_DATA_PATH,
    SELECTED_FEATURES_PATH,
)

# Deck theme colors
BG_COLOR = "#0B1220"
PANEL_COLOR = "#111A2E"
CYAN = "#00E5FF"
GREEN = "#38F29A"
CORAL = "#FF6B6B"
AMBER = "#FFD166"
TEXT_COLOR = "#E8EEF7"
MUTED_COLOR = "#8C9AB0"
GRID_COLOR = "#22304A"


def plot_model_comparison(results_df: pd.DataFrame) -> None:
    """Replaces Slide 7's illustrative bar chart with real KDDTest+ metrics."""
    order = ["Random Forest", "SVM", "Neural Network", "XGBoost"]
    df = results_df.set_index("model").reindex(order).reset_index()

    x = np.arange(len(df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.2, 4.8), facecolor=BG_COLOR)
    ax.set_facecolor(PANEL_COLOR)

    b1 = ax.bar(x - width, df["accuracy"] * 100, width, label="Accuracy %", color=CYAN)
    b2 = ax.bar(x, df["precision"] * 100, width, label="Precision %", color=GREEN)
    b3 = ax.bar(x + width, df["recall"] * 100, width, label="Recall %", color=CORAL)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                color=TEXT_COLOR,
                fontsize=8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], color=TEXT_COLOR, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)", color=MUTED_COLOR, fontsize=10)
    ax.set_title(
        "Model Performance on Untouched KDDTest+ (n = 22,544)",
        color=CYAN,
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=14,
    )
    ax.tick_params(colors=TEXT_COLOR)
    ax.yaxis.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        facecolor=BG_COLOR,
        edgecolor=GRID_COLOR,
        labelcolor=TEXT_COLOR,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        frameon=False,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID_COLOR)

    plt.tight_layout()
    out = OUTPUTS_DIR / "model_comparison.png"
    fig.savefig(out, dpi=200, facecolor=BG_COLOR)
    plt.close(fig)
    print(f"[OK] Saved -> {out}")


def plot_confusion_matrix(best_info: dict) -> None:
    """Plots the real TP/TN/FP/FN confusion matrix for the winning model."""
    m = best_info["test_metrics"]
    matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    labels = [["TN", "FP"], ["FN", "TP"]]

    fig, ax = plt.subplots(figsize=(6.2, 5.2), facecolor=BG_COLOR)
    ax.set_facecolor(PANEL_COLOR)
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")

    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            tag = labels[i][j]
            txt_color = "#FFFFFF" if val > matrix.max() * 0.5 else "#0B1220"
            ax.text(
                j,
                i,
                f"{tag}\n{val:,}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=14,
                fontweight="bold",
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Normal", "Predicted Attack"], color=TEXT_COLOR, fontsize=10)
    ax.set_yticklabels(["Actual Normal", "Actual Attack"], color=TEXT_COLOR, fontsize=10)
    ax.set_title(
        f"Confusion Matrix — {best_info['best_model_name']} (F1 = {m['f1']*100:.2f}%)",
        color=CYAN,
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=14,
    )
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    plt.setp(cbar.ax.get_yticklabels(), color=TEXT_COLOR)

    plt.tight_layout()
    out = OUTPUTS_DIR / "confusion_matrix.png"
    fig.savefig(out, dpi=200, facecolor=BG_COLOR)
    plt.close(fig)
    print(f"[OK] Saved -> {out}")


def plot_roc_curves(detailed: dict) -> None:
    roc_data = np.load(ROC_DATA_PATH)
    entries = [
        ("Random Forest", "rf_fpr", "rf_tpr", CYAN),
        ("SVM", "svm_fpr", "svm_tpr", AMBER),
        ("Neural Network", "nn_fpr", "nn_tpr", CORAL),
        ("XGBoost", "xgb_fpr", "xgb_tpr", GREEN),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 5.2), facecolor=BG_COLOR)
    ax.set_facecolor(PANEL_COLOR)

    for name, fk, tk, color in entries:
        auc = detailed[name]["test"]["roc_auc"]
        ax.plot(roc_data[fk], roc_data[tk], color=color, lw=2.2, label=f"{name} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], color=MUTED_COLOR, linestyle="--", lw=1.2, label="Random Baseline")
    ax.set_xlabel("False Positive Rate", color=MUTED_COLOR, fontsize=10)
    ax.set_ylabel("True Positive Rate (Recall)", color=MUTED_COLOR, fontsize=10)
    ax.set_title(
        "ROC Curves — All 4 Models (KDDTest+)",
        color=CYAN,
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=14,
    )
    ax.tick_params(colors=TEXT_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, loc="lower right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID_COLOR)

    plt.tight_layout()
    out = OUTPUTS_DIR / "roc_curves.png"
    fig.savefig(out, dpi=200, facecolor=BG_COLOR)
    plt.close(fig)
    print(f"[OK] Saved -> {out}")


def plot_feature_importance() -> None:
    feat = json.loads(SELECTED_FEATURES_PATH.read_text(encoding="utf-8"))
    top_n = 15
    names = [n.replace("num__", "").replace("cat__", "") for n in feat["names"][:top_n]][::-1]
    scores = feat["importances"][:top_n][::-1]

    fig, ax = plt.subplots(figsize=(8.6, 5.6), facecolor=BG_COLOR)
    ax.set_facecolor(PANEL_COLOR)
    ax.barh(names, scores, color=CYAN, height=0.62)

    ax.set_xlabel("Random Forest Feature Importance", color=MUTED_COLOR, fontsize=10)
    ax.set_title(
        "Top 15 Network Traffic Features Driving Detection",
        color=CYAN,
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=14,
    )
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.xaxis.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID_COLOR)

    plt.tight_layout()
    out = OUTPUTS_DIR / "feature_importance.png"
    fig.savefig(out, dpi=200, facecolor=BG_COLOR)
    plt.close(fig)
    print(f"[OK] Saved -> {out}")


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df = pd.read_csv(RESULTS_CSV_PATH)
    detailed = json.loads(DETAILED_METRICS_PATH.read_text(encoding="utf-8"))
    best_info = json.loads(BEST_MODEL_INFO_PATH.read_text(encoding="utf-8"))

    plot_model_comparison(results_df)
    plot_confusion_matrix(best_info)
    plot_roc_curves(detailed)
    plot_feature_importance()
    print("\nAll Slide-7 charts generated in outputs/!")


if __name__ == "__main__":
    main()
