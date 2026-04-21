"""
main.py
End-to-end credit scoring pipeline.

Usage:
    python main.py                    # full pipeline, 50k rows
    python main.py --nrows 10000      # quick run for testing
    python main.py --skip-download    # skip Kaggle download if data exists
"""

import argparse
import time
import json
from pathlib import Path

# ── Ensure src/ is on path ────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data_loader import download_data, load_train
from preprocessing import run_preprocessing
from features import (
    compute_iv_ranking, select_features_by_iv,
    build_woe_encoder, apply_woe_encoding,
)
from train import train_logistic, train_lgbm, save_selected_features
from evaluate import (
    compute_metrics, psi, interpret_psi,
    plot_roc_curves, plot_ks_curve,
    plot_score_distribution, plot_precision_recall,
    save_evaluation_report,
)
from explain import (
    build_explainer, compute_shap_values,
    shap_importance_table,
    plot_summary_beeswarm, plot_summary_bar,
    plot_waterfall_single, plot_dependence,
)


# ── Pipeline ──────────────────────────────────────────────────────────────────
def run_pipeline(nrows: int | None = 50_000, skip_download: bool = False) -> None:
    start = time.time()
    print("=" * 60)
    print("  Credit Scoring Pipeline — Oliver Wyman DNA Portfolio")
    print("=" * 60)

    # ── 1. Data ──
    print("\n[1/6] Data")
    if not skip_download:
        download_data()
    df = load_train(nrows=nrows)

    # ── 2. Preprocessing ──
    print("\n[2/6] Preprocessing")
    X_train, X_val, y_train, y_val = run_preprocessing(df)

    # ── 3. Feature selection (WoE / IV) ──
    print("\n[3/6] Feature Selection — WoE / IV")
    iv_df    = compute_iv_ranking(X_train, y_train)
    selected = select_features_by_iv(iv_df)
    woe_maps = build_woe_encoder(X_train, y_train, selected)

    X_train_woe = apply_woe_encoding(X_train, woe_maps)[selected]
    X_val_woe   = apply_woe_encoding(X_val,   woe_maps)[selected]

    save_selected_features(selected)

    # ── 4. Training ──
    print("\n[4/6] Training")
    lr_model   = train_logistic(X_train_woe, y_train, selected)
    lgbm_model = train_lgbm(X_train, y_train, X_val, y_val, selected)

    # ── 5. Evaluation ──
    print("\n[5/6] Evaluation")
    lr_train_probs   = lr_model.predict_proba(X_train_woe)[:, 1]
    lr_val_probs     = lr_model.predict_proba(X_val_woe)[:, 1]
    lgbm_train_probs = lgbm_model.predict_proba(X_train[selected])[:, 1]
    lgbm_val_probs   = lgbm_model.predict_proba(X_val[selected])[:, 1]

    lr_metrics   = compute_metrics(y_val.values, lr_val_probs,   "Logistic Regression")
    lgbm_metrics = compute_metrics(y_val.values, lgbm_val_probs, "LightGBM")

    psi_lr   = psi(lr_train_probs,   lr_val_probs)
    psi_lgbm = psi(lgbm_train_probs, lgbm_val_probs)

    plot_roc_curves(y_val.values, lr_val_probs, lgbm_val_probs)
    plot_ks_curve(y_val.values, lr_val_probs,   "Logistic Regression")
    plot_ks_curve(y_val.values, lgbm_val_probs, "LightGBM")
    plot_score_distribution(y_val.values, lr_val_probs,   "Logistic Regression")
    plot_score_distribution(y_val.values, lgbm_val_probs, "LightGBM")
    plot_precision_recall(y_val.values, lr_val_probs, lgbm_val_probs)
    save_evaluation_report(lr_metrics, lgbm_metrics, psi_lr, psi_lgbm)

    # ── 6. Explainability ──
    print("\n[6/6] Explainability — SHAP")
    background  = X_train[selected].sample(500, random_state=42)
    explainer   = build_explainer(lgbm_model, background)
    shap_values = compute_shap_values(explainer, X_val[selected])

    importance = shap_importance_table(shap_values, X_val[selected])
    plot_summary_beeswarm(shap_values, X_val[selected])
    plot_summary_bar(shap_values, X_val[selected])
    plot_waterfall_single(explainer, X_val[selected], shap_values, label="highest_risk")

    top3 = importance["feature"].head(3).tolist()
    for feat in top3:
        plot_dependence(shap_values, X_val[selected], feat)

    # ── Summary ──
    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print("  Results Summary")
    print("=" * 60)
    print(f"\n  {'Model':<25} {'AUC':>6} {'Gini':>6} {'KS':>6} {'AP':>6} {'PSI':>8}")
    print(f"  {'-'*57}")
    for m, p_val in [(lr_metrics, psi_lr), (lgbm_metrics, psi_lgbm)]:
        print(
            f"  {m['model']:<25} "
            f"{m['auc_roc']:>6.3f} "
            f"{m['gini']:>6.3f} "
            f"{m['ks_statistic']:>6.3f} "
            f"{m['avg_precision']:>6.3f} "
            f"{p_val:>8.4f}"
        )

    print(f"\n  PSI interpretation:")
    print(f"  LR   → {interpret_psi(psi_lr)}")
    print(f"  LGBM → {interpret_psi(psi_lgbm)}")
    print(f"\n  Top 3 predictors (SHAP): {', '.join(top3)}")
    print(f"\n  Pipeline completed in {elapsed:.1f}s")
    print(f"  Outputs: outputs/plots/ ({len(list(Path('outputs/plots').glob('*.png')))} plots)")
    print("=" * 60)


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Credit Scoring Pipeline")
    parser.add_argument(
        "--nrows", type=int, default=50_000,
        help="Number of rows to load (default: 50000, use None for full dataset)"
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip Kaggle download if data already exists"
    )
    args = parser.parse_args()

    run_pipeline(
        nrows=args.nrows,
        skip_download=args.skip_download,
    )