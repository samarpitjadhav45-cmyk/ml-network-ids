"""Day 2: Exploratory Data Analysis & Slide-5 Class Distribution Chart."""

import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    ATTACK_CATEGORY_MAP,
    COLUMNS,
    OUTPUTS_DIR,
    TEST_FILE,
    TRAIN_FILE,
)

# Deck-matching dark theme (from Project Presentation PDF)
BG_COLOR = "#0B1220"
PANEL_COLOR = "#111A2E"
CYAN = "#00E5FF"
GREEN = "#38F29A"
CORAL = "#FF6B6B"
TEXT_COLOR = "#E8EEF7"
MUTED_COLOR = "#8C9AB0"
GRID_COLOR = "#22304A"

CATEGORY_ORDER = ["U2R", "R2L", "Probe", "DoS", "Normal"]


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(TRAIN_FILE, names=COLUMNS)
    test_df = pd.read_csv(TEST_FILE, names=COLUMNS)
    train_df["category"] = train_df["label"].map(ATTACK_CATEGORY_MAP)
    test_df["category"] = test_df["label"].map(ATTACK_CATEGORY_MAP)
    return train_df, test_df


def save_summary_table(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cat in reversed(CATEGORY_ORDER):
        tr_cnt = int((train_df["category"] == cat).sum())
        te_cnt = int((test_df["category"] == cat).sum())
        rows.append(
            {
                "category": cat,
                "train_count": tr_cnt,
                "train_pct": round(tr_cnt / len(train_df) * 100, 2),
                "test_count": te_cnt,
                "test_pct": round(te_cnt / len(test_df) * 100, 2),
                "total_count": tr_cnt + te_cnt,
                "total_pct": round((tr_cnt + te_cnt) / (len(train_df) + len(test_df)) * 100, 2),
            }
        )
    summary_df = pd.DataFrame(rows)
    out_csv = OUTPUTS_DIR / "eda_summary.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"[OK] Saved summary table -> {out_csv}")
    return summary_df


def plot_class_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Replaces Slide 5's illustrative horizontal bar chart with real NSL-KDD percentages."""
    combined = pd.concat([train_df, test_df], ignore_index=True)
    counts = combined["category"].value_counts()
    pcts = [counts.get(cat, 0) / len(combined) * 100 for cat in CATEGORY_ORDER]
    raw_counts = [counts.get(cat, 0) for cat in CATEGORY_ORDER]

    fig, ax = plt.subplots(figsize=(8.5, 4.6), facecolor=BG_COLOR)
    ax.set_facecolor(PANEL_COLOR)

    bars = ax.barh(CATEGORY_ORDER, pcts, color=CYAN, height=0.52, edgecolor="none")

    for bar, pct, cnt in zip(bars, pcts, raw_counts):
        ax.text(
            bar.get_width() + 0.9,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.2f}%  ({cnt:,})",
            va="center",
            ha="left",
            color=TEXT_COLOR,
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlim(0, max(pcts) * 1.32)
    ax.set_xlabel("Share of Combined NSL-KDD Records (%)", color=MUTED_COLOR, fontsize=10)
    ax.set_title(
        "NSL-KDD Class Distribution (n = 148,517 Records, 41 Features)",
        color=CYAN,
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=14,
    )
    ax.tick_params(colors=TEXT_COLOR, labelsize=10)
    ax.xaxis.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID_COLOR)

    plt.tight_layout()
    out_path = OUTPUTS_DIR / "class_distribution.png"
    fig.savefig(out_path, dpi=200, facecolor=BG_COLOR)
    plt.close(fig)
    print(f"[OK] Saved Slide 5 chart -> {out_path}")


def plot_train_vs_test_binary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Shows Normal vs Attack split across KDDTrain+ and KDDTest+."""
    train_normal = int((train_df["label"] == "normal").sum())
    train_attack = len(train_df) - train_normal
    test_normal = int((test_df["label"] == "normal").sum())
    test_attack = len(test_df) - test_normal

    labels = ["KDDTrain+\n(125,973)", "KDDTest+\n(22,544)"]
    normal_vals = [train_normal, test_normal]
    attack_vals = [train_attack, test_attack]

    x = [0, 1]
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor=BG_COLOR)
    ax.set_facecolor(PANEL_COLOR)

    b1 = ax.bar([i - width / 2 for i in x], normal_vals, width, label="Normal", color=GREEN)
    b2 = ax.bar([i + width / 2 for i in x], attack_vals, width, label="Attack", color=CORAL)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1200,
                f"{int(h):,}",
                ha="center",
                va="bottom",
                color=TEXT_COLOR,
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=TEXT_COLOR, fontsize=10)
    ax.set_ylabel("Number of Connections", color=MUTED_COLOR, fontsize=10)
    ax.set_title(
        "Normal vs Attack Distribution (Train vs Test)",
        color=CYAN,
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=14,
    )
    ax.tick_params(colors=TEXT_COLOR)
    ax.yaxis.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID_COLOR)

    plt.tight_layout()
    out_path = OUTPUTS_DIR / "binary_distribution.png"
    fig.savefig(out_path, dpi=200, facecolor=BG_COLOR)
    plt.close(fig)
    print(f"[OK] Saved binary split chart -> {out_path}")


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df = load_raw_data()

    # Check unseen attack types in KDDTest+ (great viva talking point!)
    train_attacks = set(train_df["label"].unique())
    test_attacks = set(test_df["label"].unique())
    unseen_attacks = sorted(test_attacks - train_attacks)
    print(f"Total unique labels in KDDTrain+: {len(train_attacks)}")
    print(f"Total unique labels in KDDTest+ : {len(test_attacks)}")
    print(f"Unseen attack types in KDDTest+ ({len(unseen_attacks)}): {unseen_attacks}")

    summary = save_summary_table(train_df, test_df)
    print("\n" + summary.to_string(index=False))

    plot_class_distribution(train_df, test_df)
    plot_train_vs_test_binary(train_df, test_df)
    print("\nEDA complete! Open outputs/class_distribution.png to inspect your Slide 5 chart.")


if __name__ == "__main__":
    main()
