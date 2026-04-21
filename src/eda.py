"""
eda.py
Exploratory diagnostics for the Home Credit dataset.
Outputs plots to outputs/plots/ and a summary CSV to outputs/reports/.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pathlib import Path

# ── Output dirs ───────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).resolve().parent.parent
PLOTS_DIR   = ROOT_DIR / "outputs" / "plots"
REPORTS_DIR = ROOT_DIR / "outputs" / "reports"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "TARGET"


# ── 1. Missing value profile ──────────────────────────────────────────────────
def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame ranking columns by missing rate.
    Saves a bar chart of columns with >10% missing.
    """
    total = len(df)
    missing = df.isnull().sum()
    report = (
        pd.DataFrame({"missing_count": missing, "missing_pct": missing / total * 100})
        .query("missing_count > 0")
        .sort_values("missing_pct", ascending=False)
    )

    report.to_csv(REPORTS_DIR / "missing_value_report.csv")
    print(f"[eda] {len(report)} columns have missing values.")
    print(f"[eda] Columns >40% missing: {(report['missing_pct'] > 40).sum()}")

    # Plot columns with >10% missing
    to_plot = report[report["missing_pct"] > 10]
    if not to_plot.empty:
        fig, ax = plt.subplots(figsize=(10, max(4, len(to_plot) * 0.3)))
        ax.barh(to_plot.index, to_plot["missing_pct"], color="#c0392b")
        ax.set_xlabel("Missing %")
        ax.set_title("Features with >10% Missing Values")
        ax.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax.invert_yaxis()
        plt.tight_layout()
        fig.savefig(PLOTS_DIR / "missing_values.png", dpi=150)
        plt.close(fig)
        print("[eda] Saved: missing_values.png")

    return report


# ── 2. Target distribution ────────────────────────────────────────────────────
def plot_target_distribution(df: pd.DataFrame) -> None:
    counts = df[TARGET_COL].value_counts()
    labels = ["Non-Default (0)", "Default (1)"]
    colors = ["#2ecc71", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=colors, width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 500,
            f"{val:,}\n({val/len(df)*100:.1f}%)",
            ha="center", va="bottom", fontsize=10
        )
    ax.set_ylabel("Count")
    ax.set_title("Target Distribution (Class Imbalance)")
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "target_distribution.png", dpi=150)
    plt.close(fig)
    print("[eda] Saved: target_distribution.png")


# ── 3. Numeric feature distributions ─────────────────────────────────────────
def plot_numeric_distributions(df: pd.DataFrame, top_n: int = 12) -> None:
    """
    Plot distributions of top_n numeric features split by target.
    Selects features with highest absolute correlation to TARGET.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c != TARGET_COL]

    # Rank by absolute correlation with target
    corr = df[num_cols].corrwith(df[TARGET_COL]).abs().sort_values(ascending=False)
    selected = corr.head(top_n).index.tolist()

    n_cols = 3
    n_rows = (top_n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3))
    axes = axes.flatten()

    for i, col in enumerate(selected):
        ax = axes[i]
        for target_val, color, label in [(0, "#2ecc71", "Non-Default"), (1, "#e74c3c", "Default")]:
            subset = df[df[TARGET_COL] == target_val][col].dropna()
            # Clip extreme outliers for readability
            p1, p99 = subset.quantile(0.01), subset.quantile(0.99)
            subset = subset.clip(p1, p99)
            ax.hist(subset, bins=40, alpha=0.5, color=color, label=label, density=True)
        ax.set_title(f"{col}\n(|r|={corr[col]:.3f})", fontsize=8)
        ax.set_xlabel("")
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7)

    # Hide unused subplots
    for j in range(len(selected), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Numeric Feature Distributions by Default Status", fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "numeric_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[eda] Saved: numeric_distributions.png")


# ── 4. Correlation with target (top features) ─────────────────────────────────
def plot_target_correlations(df: pd.DataFrame, top_n: int = 20) -> None:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c != TARGET_COL]

    corr = df[num_cols].corrwith(df[TARGET_COL]).sort_values()
    # Take top_n most negative and top_n most positive
    selected = pd.concat([corr.head(top_n // 2), corr.tail(top_n // 2)])

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ["#e74c3c" if v > 0 else "#2980b9" for v in selected.values]
    ax.barh(selected.index, selected.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pearson Correlation with TARGET")
    ax.set_title("Feature Correlation with Default (TARGET)")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "target_correlations.png", dpi=150)
    plt.close(fig)
    print("[eda] Saved: target_correlations.png")


# ── 5. Categorical feature default rates ─────────────────────────────────────
def plot_categorical_default_rates(df: pd.DataFrame, top_n: int = 6) -> None:
    """
    For the top_n categorical columns (by cardinality ≤ 10),
    plot default rate per category.
    """
    cat_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
    # Keep only low-cardinality categoricals
    cat_cols = [c for c in cat_cols if df[c].nunique() <= 10][:top_n]

    if not cat_cols:
        print("[eda] No low-cardinality categorical columns found.")
        return

    n_cols = 2
    n_rows = (len(cat_cols) + 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 4))
    axes = axes.flatten()

    for i, col in enumerate(cat_cols):
        ax = axes[i]
        rate = df.groupby(col)[TARGET_COL].mean().sort_values(ascending=False)
        bars = ax.bar(rate.index, rate.values * 100, color="#8e44ad")
        ax.set_title(f"Default Rate by {col}", fontsize=9)
        ax.set_ylabel("Default Rate (%)")
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        for bar, val in zip(bars, rate.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{val*100:.1f}%",
                ha="center", va="bottom", fontsize=7
            )

    for j in range(len(cat_cols), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "categorical_default_rates.png", dpi=150)
    plt.close(fig)
    print("[eda] Saved: categorical_default_rates.png")


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import load_train

    df = load_train(nrows=50_000)

    missing_report = missing_value_report(df)
    print("\n── Top 10 missing columns ──")
    print(missing_report.head(10).to_string())

    plot_target_distribution(df)
    plot_numeric_distributions(df)
    plot_target_correlations(df)
    plot_categorical_default_rates(df)

    print("\n[eda] All done. Check outputs/plots/")