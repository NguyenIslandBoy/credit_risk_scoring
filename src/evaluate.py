"""
evaluate.py
Model evaluation using credit-risk-standard metrics.

Metrics:
    AUC-ROC     — standard discriminatory power measure
    Gini        — 2 * AUC - 1; primary metric in credit risk reporting
    KS Statistic— max separation between cumulative default/non-default distributions
    Avg Precision— area under precision-recall curve; robust under class imbalance
    PSI         — Population Stability Index; flags distribution shift between
                  train and validation (PSI > 0.25 = significant shift)

References:
    Siddiqi (2006) — Credit Risk Scorecards
    Basel II/III   — Internal Ratings-Based approach documentation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import sys
import json

from sklearn.metrics import (
    roc_auc_score, roc_curve,
    average_precision_score, precision_recall_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import PLOTS_DIR, REPORTS_DIR, TARGET_COL


# ── Core metrics ──────────────────────────────────────────────────────────────
def gini(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return 2 * roc_auc_score(y_true, y_prob) - 1


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    KS = max|F_defaults(t) - F_non_defaults(t)| across all thresholds t.
    Measures the model's ability to separate defaulters from non-defaulters.
    KS > 0.40 is generally considered good in retail credit.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "model",
) -> dict:
    auc  = roc_auc_score(y_true, y_prob)
    metrics = {
        "model":             model_name,
        "auc_roc":           round(auc, 4),
        "gini":              round(gini(y_true, y_prob), 4),
        "ks_statistic":      round(ks_statistic(y_true, y_prob), 4),
        "avg_precision":     round(average_precision_score(y_true, y_prob), 4),
    }
    return metrics


# ── PSI ───────────────────────────────────────────────────────────────────────
def psi(
    train_probs: np.ndarray,
    val_probs: np.ndarray,
    bins: int = 10,
) -> float:
    """
    Population Stability Index.
    Measures score distribution shift between train and validation.

    PSI < 0.10  → No significant shift
    PSI 0.10–0.25 → Moderate shift — monitor
    PSI > 0.25  → Significant shift — investigate
    """
    breakpoints = np.percentile(train_probs, np.linspace(0, 100, bins + 1))
    breakpoints[0]  = -np.inf
    breakpoints[-1] =  np.inf

    train_counts = np.histogram(train_probs, bins=breakpoints)[0]
    val_counts   = np.histogram(val_probs,   bins=breakpoints)[0]

    train_pct = train_counts / len(train_probs)
    val_pct   = val_counts   / len(val_probs)

    # Avoid log(0)
    train_pct = np.where(train_pct == 0, 1e-10, train_pct)
    val_pct   = np.where(val_pct   == 0, 1e-10, val_pct)

    psi_val = np.sum((val_pct - train_pct) * np.log(val_pct / train_pct))
    return round(float(psi_val), 4)


def interpret_psi(psi_val: float) -> str:
    if psi_val < 0.10:   return "Stable — no action needed"
    elif psi_val < 0.25: return "Moderate shift — monitor closely"
    else:                return "Significant shift — investigate"


# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_roc_curves(
    y_true: np.ndarray,
    lr_probs: np.ndarray,
    lgbm_probs: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))

    for probs, name, color in [
        (lr_probs,   "Logistic Regression", "#2980b9"),
        (lgbm_probs, "LightGBM",            "#27ae60"),
    ]:
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        gini_val = 2 * auc - 1
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f}, Gini={gini_val:.3f})", color=color)

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Scorecard vs Challenger")
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)
    print("[evaluate] Saved: roc_curves.png")


def plot_ks_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
) -> None:
    """
    KS curve: cumulative % of defaults vs non-defaults by score decile.
    The KS statistic is the maximum vertical gap between the two curves.
    """
    df = pd.DataFrame({"prob": y_prob, "target": y_true})
    df = df.sort_values("prob", ascending=False).reset_index(drop=True)

    total_defaults     = y_true.sum()
    total_non_defaults = (y_true == 0).sum()

    df["cum_defaults"]     = (df["target"] == 1).cumsum() / total_defaults
    df["cum_non_defaults"] = (df["target"] == 0).cumsum() / total_non_defaults
    df["ks_gap"]           = df["cum_defaults"] - df["cum_non_defaults"]

    ks_val = df["ks_gap"].max()
    ks_idx = df["ks_gap"].idxmax()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df.index / len(df), df["cum_defaults"],     color="#e74c3c", label="Cumulative Defaults")
    ax.plot(df.index / len(df), df["cum_non_defaults"], color="#2980b9", label="Cumulative Non-Defaults")
    ax.axvline(ks_idx / len(df), color="gray", linestyle="--", linewidth=0.8)
    ax.annotate(
        f"KS = {ks_val:.3f}",
        xy=(ks_idx / len(df), df.loc[ks_idx, "cum_defaults"]),
        xytext=(ks_idx / len(df) + 0.05, df.loc[ks_idx, "cum_defaults"] - 0.1),
        fontsize=10, color="black",
        arrowprops=dict(arrowstyle="->", color="black"),
    )
    ax.set_xlabel("Proportion of Population (sorted by score)")
    ax.set_ylabel("Cumulative %")
    ax.set_title(f"KS Curve — {model_name} (KS={ks_val:.3f})")
    ax.legend()
    plt.tight_layout()
    fname = f"ks_curve_{model_name.lower().replace(' ', '_')}.png"
    fig.savefig(PLOTS_DIR / fname, dpi=150)
    plt.close(fig)
    print(f"[evaluate] Saved: {fname}")


def plot_score_distribution(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
) -> None:
    """
    Overlay predicted probability distributions for defaults vs non-defaults.
    Good separation = two distinct humps. Poor separation = overlapping distributions.
    """
    df = pd.DataFrame({"prob": y_prob, "target": y_true})

    fig, ax = plt.subplots(figsize=(8, 4))
    for target_val, color, label in [(0, "#2980b9", "Non-Default"), (1, "#e74c3c", "Default")]:
        subset = df[df["target"] == target_val]["prob"]
        ax.hist(subset, bins=40, alpha=0.6, color=color, label=label, density=True)

    ax.set_xlabel("Predicted Default Probability")
    ax.set_ylabel("Density")
    ax.set_title(f"Score Distribution by Class — {model_name}")
    ax.legend()
    plt.tight_layout()
    fname = f"score_dist_{model_name.lower().replace(' ', '_')}.png"
    fig.savefig(PLOTS_DIR / fname, dpi=150)
    plt.close(fig)
    print(f"[evaluate] Saved: {fname}")


def plot_precision_recall(
    y_true: np.ndarray,
    lr_probs: np.ndarray,
    lgbm_probs: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))

    for probs, name, color in [
        (lr_probs,   "Logistic Regression", "#2980b9"),
        (lgbm_probs, "LightGBM",            "#27ae60"),
    ]:
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(rec, prec, label=f"{name} (AP={ap:.3f})", color=color)

    baseline = y_true.mean()
    ax.axhline(baseline, color="gray", linestyle="--",
               linewidth=0.8, label=f"Baseline (={baseline:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "precision_recall.png", dpi=150)
    plt.close(fig)
    print("[evaluate] Saved: precision_recall.png")


# ── Summary report ────────────────────────────────────────────────────────────
def save_evaluation_report(
    lr_metrics: dict,
    lgbm_metrics: dict,
    psi_lr: float,
    psi_lgbm: float,
) -> None:
    report = {
        "models": [lr_metrics, lgbm_metrics],
        "psi": {
            "logistic_regression": {
                "psi": psi_lr,
                "interpretation": interpret_psi(psi_lr),
            },
            "lgbm": {
                "psi": psi_lgbm,
                "interpretation": interpret_psi(psi_lgbm),
            },
        },
    }
    path = REPORTS_DIR / "evaluation_report.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[evaluate] Saved: evaluation_report.json")


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import joblib
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import load_train
    from preprocessing import run_preprocessing
    from features import (
        compute_iv_ranking, select_features_by_iv,
        build_woe_encoder, apply_woe_encoding,
    )
    from train import load_selected_features

    # ── Data prep ──
    df = load_train(nrows=50_000)
    X_train, X_val, y_train, y_val = run_preprocessing(df)

    iv_df    = compute_iv_ranking(X_train, y_train)
    selected = select_features_by_iv(iv_df)
    woe_maps = build_woe_encoder(X_train, y_train, selected)

    X_train_woe = apply_woe_encoding(X_train, woe_maps)[selected]
    X_val_woe   = apply_woe_encoding(X_val,   woe_maps)[selected]

    # ── Load models ──
    lr_model   = joblib.load(REPORTS_DIR.parent / "models" / "logistic_scorecard.pkl")
    lgbm_model = joblib.load(REPORTS_DIR.parent / "models" / "lgbm_challenger.pkl")

    # ── Predictions ──
    lr_train_probs   = lr_model.predict_proba(X_train_woe)[:, 1]
    lr_val_probs     = lr_model.predict_proba(X_val_woe)[:, 1]
    lgbm_train_probs = lgbm_model.predict_proba(X_train[selected])[:, 1]
    lgbm_val_probs   = lgbm_model.predict_proba(X_val[selected])[:, 1]

    # ── Metrics ──
    lr_metrics   = compute_metrics(y_val.values, lr_val_probs,   "Logistic Regression")
    lgbm_metrics = compute_metrics(y_val.values, lgbm_val_probs, "LightGBM")

    print("\n── Validation Metrics ──")
    for m in [lr_metrics, lgbm_metrics]:
        print(f"\n{m['model']}")
        for k, v in m.items():
            if k != "model":
                print(f"  {k:<20} {v}")

    # ── PSI ──
    psi_lr   = psi(lr_train_probs,   lr_val_probs)
    psi_lgbm = psi(lgbm_train_probs, lgbm_val_probs)

    print(f"\n── PSI ──")
    print(f"  LR   PSI: {psi_lr}   → {interpret_psi(psi_lr)}")
    print(f"  LGBM PSI: {psi_lgbm} → {interpret_psi(psi_lgbm)}")

    # ── Plots ──
    plot_roc_curves(y_val.values, lr_val_probs, lgbm_val_probs)
    plot_ks_curve(y_val.values, lr_val_probs,   "Logistic Regression")
    plot_ks_curve(y_val.values, lgbm_val_probs, "LightGBM")
    plot_score_distribution(y_val.values, lr_val_probs,   "Logistic Regression")
    plot_score_distribution(y_val.values, lgbm_val_probs, "LightGBM")
    plot_precision_recall(y_val.values, lr_val_probs, lgbm_val_probs)

    save_evaluation_report(lr_metrics, lgbm_metrics, psi_lr, psi_lgbm)

    print("\n[evaluate] ✓ All done. Check outputs/plots/ and outputs/reports/")