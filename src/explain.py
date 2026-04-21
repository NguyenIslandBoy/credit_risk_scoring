"""
explain.py
SHAP-based model explainability for the LightGBM challenger model.

Outputs:
    - Summary plot (beeswarm)  — global feature importance with direction
    - Bar plot                 — mean absolute SHAP values ranked
    - Waterfall plot           — single prediction explanation (highest-risk applicant)
    - Dependence plots         — top 3 features: SHAP value vs feature value

Why SHAP over built-in feature importance:
    LightGBM's native importance (split count / gain) tells you which features
    are used most — not how they affect predictions. SHAP gives:
        1. Direction  — does higher value increase or decrease default risk?
        2. Magnitude  — by how much, per prediction?
        3. Interactions — how does one feature's effect change with another?
    This is what a credit risk team needs to explain decisions to regulators.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import PLOTS_DIR, REPORTS_DIR, MODELS_DIR, TARGET_COL


# ── Build SHAP explainer ──────────────────────────────────────────────────────
def build_explainer(model, X_sample: pd.DataFrame) -> shap.TreeExplainer:
    """
    TreeExplainer is exact (not approximate) for tree-based models.
    Uses a background sample to compute expected values efficiently.
    """
    explainer = shap.TreeExplainer(
        model,
        data=X_sample,
        feature_perturbation="interventional",
        model_output="probability",
    )
    print(f"[explain] TreeExplainer built. Expected value: {explainer.expected_value:.4f}")
    return explainer


def compute_shap_values(
    explainer: shap.TreeExplainer,
    X: pd.DataFrame,
) -> np.ndarray:
    """
    Compute SHAP values for X.
    Returns array of shape (n_samples, n_features).
    check_additivity=False needed when model_output='probability'
    due to floating point precision in probability space.
    """
    shap_values = explainer.shap_values(X, check_additivity=False)
    print(f"[explain] SHAP values computed: {shap_values.shape}")
    return shap_values


# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_summary_beeswarm(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    max_display: int = 13,
) -> None:
    """
    Beeswarm plot: each dot is one prediction.
    X-axis = SHAP value (impact on model output).
    Colour = feature value (red=high, blue=low).
    Gives direction + magnitude + distribution in one view.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        shap_values, X,
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    plt.title("SHAP Summary — Feature Impact on Default Probability")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[explain] Saved: shap_summary_beeswarm.png")


def plot_summary_bar(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    max_display: int = 13,
) -> None:
    """
    Bar plot: mean |SHAP| per feature — cleaner for presentations.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    shap.summary_plot(
        shap_values, X,
        plot_type="bar",
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    plt.title("Mean |SHAP| — Global Feature Importance")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "shap_summary_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[explain] Saved: shap_summary_bar.png")


def plot_waterfall_single(
    explainer: shap.TreeExplainer,
    X: pd.DataFrame,
    shap_values: np.ndarray,
    label: str = "highest_risk",
) -> None:
    """
    Waterfall plot for a single applicant.
    Shows how each feature pushes the prediction above/below the baseline.
    Most useful for explaining an individual decision — e.g. to a loan officer.
    """
    if label == "highest_risk":
        # Pick applicant with highest predicted default probability
        total_shap = shap_values.sum(axis=1)
        idx = int(np.argmax(total_shap))
    else:
        idx = 0

    explanation = shap.Explanation(
        values=shap_values[idx],
        base_values=explainer.expected_value,
        data=X.iloc[idx].values,
        feature_names=X.columns.tolist(),
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.waterfall_plot(explanation, max_display=13, show=False)
    plt.title(f"SHAP Waterfall — {label.replace('_', ' ').title()} Applicant")
    plt.tight_layout()
    fname = f"shap_waterfall_{label}.png"
    fig.savefig(PLOTS_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[explain] Saved: {fname}")


def plot_dependence(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    feature: str,
    interaction_feature: str = "auto",
) -> None:
    """
    Dependence plot: SHAP value vs feature value for one feature.
    Colour = interaction feature (auto-selected by SHAP if 'auto').
    Reveals non-linearity and interaction effects.
    """
    if feature not in X.columns:
        print(f"[explain] Feature '{feature}' not in X — skipping dependence plot.")
        return

    feat_idx = X.columns.tolist().index(feature)

    fig, ax = plt.subplots(figsize=(8, 5))
    shap.dependence_plot(
        feat_idx,
        shap_values,
        X,
        interaction_index=interaction_feature,
        ax=ax,
        show=False,
    )
    ax.set_title(f"SHAP Dependence — {feature}")
    plt.tight_layout()
    fname = f"shap_dependence_{feature.lower()[:30]}.png"
    fig.savefig(PLOTS_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[explain] Saved: {fname}")


# ── SHAP importance table ─────────────────────────────────────────────────────
def shap_importance_table(
    shap_values: np.ndarray,
    X: pd.DataFrame,
) -> pd.DataFrame:
    """
    Returns a DataFrame of mean |SHAP| per feature, sorted descending.
    Saved to reports for documentation.
    """
    importance = pd.DataFrame({
        "feature":    X.columns,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    importance.to_csv(REPORTS_DIR / "shap_importance.csv", index=False)
    print("[explain] Saved: shap_importance.csv")
    return importance


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import load_train
    from preprocessing import run_preprocessing
    from features import (
        compute_iv_ranking, select_features_by_iv,
        build_woe_encoder, apply_woe_encoding,
    )

    # ── Data prep ──
    df = load_train(nrows=50_000)
    X_train, X_val, y_train, y_val = run_preprocessing(df)

    iv_df    = compute_iv_ranking(X_train, y_train)
    selected = select_features_by_iv(iv_df)
    woe_maps = build_woe_encoder(X_train, y_train, selected)

    # LGBM uses raw features, not WoE
    X_train_raw = X_train[selected]
    X_val_raw   = X_val[selected]

    # ── Load model ──
    lgbm_model = joblib.load(MODELS_DIR / "lgbm_challenger.pkl")

    # Use a background sample for explainer (500 rows is enough)
    background = X_train_raw.sample(500, random_state=42)

    # ── SHAP ──
    explainer   = build_explainer(lgbm_model, background)
    shap_values = compute_shap_values(explainer, X_val_raw)

    # ── Importance table ──
    importance = shap_importance_table(shap_values, X_val_raw)
    print("\n── SHAP Feature Importance ──")
    print(importance.to_string(index=False))

    # ── Plots ──
    plot_summary_beeswarm(shap_values, X_val_raw)
    plot_summary_bar(shap_values, X_val_raw)
    plot_waterfall_single(explainer, X_val_raw, shap_values, label="highest_risk")

    # Dependence plots for top 3 features
    top3 = importance["feature"].head(3).tolist()
    for feat in top3:
        plot_dependence(shap_values, X_val_raw, feat)

    print("\n[explain] ✓ All done. Check outputs/plots/")