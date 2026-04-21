"""
features.py
Weight of Evidence (WoE) and Information Value (IV) feature selection.

Theory:
    WoE_i = ln(Distribution of Events_i / Distribution of Non-Events_i)
    IV     = Σ (Distribution of Events_i - Distribution of Non-Events_i) * WoE_i

IV interpretation (Siddiqi, 2006):
    < 0.02  → Useless predictor
    0.02–0.10 → Weak
    0.10–0.30 → Medium
    0.30–0.50 → Strong
    > 0.50  → Suspiciously strong (possible leakage — flag for review)

Note: WoE encoding is applied to training data only, then mapped to validation
data using the learned bins. This prevents data leakage.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    TARGET_COL, RANDOM_STATE,
    IV_WEAK_THRESHOLD, IV_STRONG_THRESHOLD, WOE_BINS,
    REPORTS_DIR, PLOTS_DIR,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ── Core WoE/IV calculation ───────────────────────────────────────────────────
def calculate_woe_iv(
    df: pd.DataFrame,
    feature: str,
    target: str = TARGET_COL,
    bins: int = WOE_BINS,
) -> tuple[pd.DataFrame, float]:
    """
    Calculate WoE and IV for a single feature.

    Returns:
        woe_df  : DataFrame with bin-level WoE values
        iv      : scalar Information Value for the feature
    """
    tmp = df[[feature, target]].copy()

    # Bin continuous features; leave categoricals as-is
    if tmp[feature].dtype in [np.float64, np.float32, np.int64, np.int32]:
        try:
            tmp["bin"] = pd.qcut(tmp[feature], q=bins, duplicates="drop")
        except ValueError:
            # Too few unique values for quantile binning — use value directly
            tmp["bin"] = tmp[feature].astype(str)
    else:
        tmp["bin"] = tmp[feature].astype(str)

    total_events     = tmp[target].sum()
    total_nonevents  = (tmp[target] == 0).sum()

    if total_events == 0 or total_nonevents == 0:
        return pd.DataFrame(), 0.0

    grouped = tmp.groupby("bin", observed=True)[target].agg(
        events=lambda x: (x == 1).sum(),
        nonevents=lambda x: (x == 0).sum(),
    ).reset_index()

    grouped["dist_events"]     = grouped["events"]     / total_events
    grouped["dist_nonevents"]  = grouped["nonevents"]  / total_nonevents

    # Replace zeros to avoid log(0)
    grouped["dist_events"]    = grouped["dist_events"].replace(0, 1e-10)
    grouped["dist_nonevents"] = grouped["dist_nonevents"].replace(0, 1e-10)

    grouped["woe"] = np.log(grouped["dist_events"] / grouped["dist_nonevents"])
    grouped["iv"]  = (grouped["dist_events"] - grouped["dist_nonevents"]) * grouped["woe"]

    iv = grouped["iv"].sum()
    grouped["feature"] = feature

    return grouped[["feature", "bin", "events", "nonevents", "dist_events",
                     "dist_nonevents", "woe", "iv"]], iv


# ── IV ranking across all features ───────────────────────────────────────────
def compute_iv_ranking(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """
    Compute IV for every feature in X_train.
    Returns a DataFrame sorted by IV descending.
    """
    df = X_train.copy()
    df[TARGET_COL] = y_train.values

    iv_records = []
    for col in X_train.columns:
        _, iv = calculate_woe_iv(df, col)
        iv_records.append({"feature": col, "iv": iv})

    iv_df = (
        pd.DataFrame(iv_records)
        .sort_values("iv", ascending=False)
        .reset_index(drop=True)
    )

    # Label predictive strength
    def _label(iv):
        if iv < IV_WEAK_THRESHOLD:       return "Useless"
        elif iv < 0.10:                  return "Weak"
        elif iv < 0.30:                  return "Medium"
        elif iv < IV_STRONG_THRESHOLD:   return "Strong"
        else:                            return "Suspicious (check leakage)"

    iv_df["strength"] = iv_df["iv"].apply(_label)
    iv_df.to_csv(REPORTS_DIR / "iv_ranking.csv", index=False)
    print(f"[features] IV ranking computed for {len(iv_df)} features. Saved to iv_ranking.csv")
    return iv_df


# ── Feature selection by IV ───────────────────────────────────────────────────
def select_features_by_iv(
    iv_df: pd.DataFrame,
    weak_threshold: float = IV_WEAK_THRESHOLD,
    strong_threshold: float = IV_STRONG_THRESHOLD,
) -> list[str]:
    """
    Select features within IV thresholds.
    Excludes useless (<weak_threshold) and suspicious (>strong_threshold).
    """
    selected = iv_df[
        (iv_df["iv"] >= weak_threshold) &
        (iv_df["iv"] <= strong_threshold)
    ]["feature"].tolist()

    suspicious = iv_df[iv_df["iv"] > strong_threshold]["feature"].tolist()
    useless    = iv_df[iv_df["iv"] < weak_threshold]["feature"].tolist()

    print(f"[features] Selected:   {len(selected)} features")
    print(f"[features] Useless:    {len(useless)} features (IV < {weak_threshold})")
    if suspicious:
        print(f"[features] Suspicious: {suspicious} — review for leakage")

    return selected


# ── WoE encoding ─────────────────────────────────────────────────────────────
def build_woe_encoder(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    selected_features: list[str],
    bins: int = WOE_BINS,
) -> dict[str, dict]:
    """
    Build WoE mapping AND store bin edges from training data.
    Returns dict: {feature: {"edges": [...], "woe_map": {bin_label: woe}}}
    """
    df = X_train[selected_features].copy()
    df[TARGET_COL] = y_train.values

    woe_encoder = {}
    for col in selected_features:
        series = df[col]
        if series.dtype in [np.float64, np.float32, np.int64, np.int32]:
            try:
                binned, edges = pd.qcut(
                    series, q=bins, duplicates="drop", retbins=True
                )
                edges[0]  = -np.inf
                edges[-1] =  np.inf
            except ValueError:
                edges = None
                binned = series.astype(str)
        else:
            edges = None
            binned = series.astype(str)

        tmp = pd.DataFrame({col: binned, TARGET_COL: df[TARGET_COL]})
        total_events    = tmp[TARGET_COL].sum()
        total_nonevents = (tmp[TARGET_COL] == 0).sum()

        grouped = tmp.groupby(col, observed=True)[TARGET_COL].agg(
            events=lambda x: (x == 1).sum(),
            nonevents=lambda x: (x == 0).sum(),
        ).reset_index()

        grouped["dist_events"]    = (grouped["events"]    / total_events).replace(0, 1e-10)
        grouped["dist_nonevents"] = (grouped["nonevents"] / total_nonevents).replace(0, 1e-10)
        grouped["woe"] = np.log(
            grouped["dist_events"] / grouped["dist_nonevents"]
        )

        woe_map = dict(zip(grouped[col].astype(str), grouped["woe"]))
        woe_encoder[col] = {"edges": edges, "woe_map": woe_map}

    print(f"[features] WoE encoder built for {len(woe_encoder)} features.")
    return woe_encoder


def apply_woe_encoding(
    X: pd.DataFrame,
    woe_encoder: dict,
) -> pd.DataFrame:
    """
    Apply WoE encoding using bin edges learned from training data.
    Uses pd.cut (fixed edges) — not pd.qcut — to prevent leakage.
    Unseen bins filled with 0 (neutral WoE).
    """
    X_woe = X.copy()
    for col, encoder in woe_encoder.items():
        if col not in X_woe.columns:
            continue
        edges   = encoder["edges"]
        woe_map = encoder["woe_map"]

        if edges is not None:
            binned = pd.cut(X_woe[col], bins=edges, include_lowest=True)
        else:
            binned = X_woe[col].astype(str)

        X_woe[col] = binned.astype(str).map(woe_map).fillna(0)

    return X_woe


# ── Visualisation ─────────────────────────────────────────────────────────────
def plot_iv_ranking(iv_df: pd.DataFrame, top_n: int = 30) -> None:
    to_plot = iv_df.head(top_n).sort_values("iv")
    colors = {
        "Useless":                  "#bdc3c7",
        "Weak":                     "#f39c12",
        "Medium":                   "#2980b9",
        "Strong":                   "#27ae60",
        "Suspicious (check leakage)": "#e74c3c",
    }
    bar_colors = [colors.get(s, "#7f8c8d") for s in to_plot["strength"]]

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
    ax.barh(to_plot["feature"], to_plot["iv"], color=bar_colors)
    ax.axvline(IV_WEAK_THRESHOLD, color="orange", linestyle="--",
               linewidth=1, label=f"Weak threshold ({IV_WEAK_THRESHOLD})")
    ax.axvline(0.10, color="#2980b9", linestyle="--",
               linewidth=1, label="Medium threshold (0.10)")
    ax.axvline(0.30, color="#27ae60", linestyle="--",
               linewidth=1, label="Strong threshold (0.30)")
    ax.set_xlabel("Information Value (IV)")
    ax.set_title(f"Feature IV Ranking (Top {top_n})")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "iv_ranking.png", dpi=150)
    plt.close(fig)
    print("[features] Saved: iv_ranking.png")


def plot_woe_bins(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature: str,
    bins: int = WOE_BINS,
) -> None:
    """Plot WoE values per bin for a single feature."""
    df = X_train[[feature]].copy()
    df[TARGET_COL] = y_train.values
    woe_df, iv = calculate_woe_iv(df, feature, bins=bins)

    if woe_df.empty:
        print(f"[features] Cannot plot WoE for {feature} — empty result.")
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#e74c3c" if w > 0 else "#2980b9" for w in woe_df["woe"]]
    ax.bar(range(len(woe_df)), woe_df["woe"], color=colors)
    ax.set_xticks(range(len(woe_df)))
    ax.set_xticklabels(
        [str(b)[:20] for b in woe_df["bin"]],
        rotation=45, ha="right", fontsize=7
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("WoE")
    ax.set_title(f"WoE by Bin — {feature} (IV={iv:.4f})")
    plt.tight_layout()
    fname = f"woe_{feature.lower()[:30]}.png"
    fig.savefig(PLOTS_DIR / fname, dpi=150)
    plt.close(fig)
    print(f"[features] Saved: {fname}")


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import load_train
    from preprocessing import run_preprocessing

    df = load_train(nrows=50_000)
    X_train, X_val, y_train, y_val = run_preprocessing(df)

    # IV ranking
    iv_df = compute_iv_ranking(X_train, y_train)

    print("\n── Top 15 features by IV ──")
    print(iv_df.head(15).to_string(index=False))

    print("\n── IV strength distribution ──")
    print(iv_df["strength"].value_counts().to_string())

    # Feature selection
    selected = select_features_by_iv(iv_df)

    # WoE encoding
    woe_maps = build_woe_encoder(X_train, y_train, selected)
    X_train_woe = apply_woe_encoding(X_train, woe_maps)
    X_val_woe   = apply_woe_encoding(X_val,   woe_maps)

    print(f"\n[features] X_train_woe shape: {X_train_woe.shape}")
    print(f"[features] X_val_woe shape:   {X_val_woe.shape}")

    # Plots
    plot_iv_ranking(iv_df)

    # WoE bin plot for top feature
    top_feature = iv_df.iloc[0]["feature"]
    plot_woe_bins(X_train, y_train, top_feature)

    print("\n[features] ✓ All done.")