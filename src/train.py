"""
train.py
Trains two models:
    1. Logistic Regression scorecard  — interpretable, industry-standard baseline
    2. LightGBM                       — challenger model

Both are trained on WoE-encoded features selected by IV.
Models and feature lists are persisted to outputs/models/.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import sys

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    TARGET_COL, RANDOM_STATE,
    LOGISTIC_MAX_ITER, LGBM_PARAMS,
    MODELS_DIR, REPORTS_DIR,
)


# ── Logistic Regression (Scorecard baseline) ──────────────────────────────────
def train_logistic(
    X_train_woe: pd.DataFrame,
    y_train: pd.Series,
    selected_features: list[str],
) -> Pipeline:
    """
    Logistic regression on WoE-encoded selected features.
    StandardScaler included in pipeline — WoE values are already
    normalised in direction but may differ in scale.

    Why logistic regression for credit scoring:
    - Coefficients are directly interpretable as log-odds
    - Regulatory frameworks (Basel, IFRS9) often require explainability
    - Forms the basis of the points-based scorecard
    """
    X = X_train_woe[selected_features]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=LOGISTIC_MAX_ITER,
            # class_weight="balanced",   # handles 92/8 imbalance
            random_state=RANDOM_STATE,
            solver="lbfgs",
            C=0.1,                     # mild regularisation — reduces overfitting on weak features
        ))
    ])

    pipe.fit(X, y_train)
    print(f"[train] Logistic Regression trained on {X.shape[0]:,} rows × {X.shape[1]} features.")

    # Save
    joblib.dump(pipe, MODELS_DIR / "logistic_scorecard.pkl")
    print("[train] Saved: logistic_scorecard.pkl")
    return pipe


# ── LightGBM (Challenger) ─────────────────────────────────────────────────────
def train_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    selected_features: list[str],
) -> lgb.LGBMClassifier:
    """
    LightGBM trained on raw (non-WoE) selected features.
    LightGBM handles non-linearity and interactions natively,
    so WoE encoding is not needed — and would actually destroy
    information by binning continuous features.

    Uses early stopping on validation AUC to prevent overfitting.
    scale_pos_weight balances the 92/8 class imbalance.
    """
    X_tr = X_train[selected_features]
    X_vl = X_val[selected_features]

    # scale_pos_weight = non-default count / default count
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    params = {**LGBM_PARAMS, "scale_pos_weight": round(scale_pos_weight, 2)}

    # LightGBM >= 4.0 uses callbacks for early stopping
    callbacks = [
        lgb.early_stopping(stopping_rounds=params.pop("early_stopping_rounds")),
        lgb.log_evaluation(period=50),
    ]

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr, y_train,
        eval_set=[(X_vl, y_val)],
        callbacks=callbacks,
    )

    print(f"\n[train] LightGBM trained. Best iteration: {model.best_iteration_}")
    print(f"[train] scale_pos_weight used: {scale_pos_weight:.2f}")

    # Save
    joblib.dump(model, MODELS_DIR / "lgbm_challenger.pkl")
    print("[train] Saved: lgbm_challenger.pkl")
    return model


# ── Feature list persistence ──────────────────────────────────────────────────
def save_selected_features(selected_features: list[str]) -> None:
    """Persist feature list so evaluate/explain modules use identical features."""
    path = MODELS_DIR / "selected_features.txt"
    with open(path, "w") as f:
        f.write("\n".join(selected_features))
    print(f"[train] Saved: selected_features.txt ({len(selected_features)} features)")


def load_selected_features() -> list[str]:
    path = MODELS_DIR / "selected_features.txt"
    with open(path) as f:
        return [line.strip() for line in f.readlines()]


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

    # ── IV + WoE ──
    iv_df    = compute_iv_ranking(X_train, y_train)
    selected = select_features_by_iv(iv_df)
    woe_maps = build_woe_encoder(X_train, y_train, selected)

    X_train_woe = apply_woe_encoding(X_train, woe_maps)[selected]
    X_val_woe   = apply_woe_encoding(X_val,   woe_maps)[selected]

    # ── Train ──
    lr_model   = train_logistic(X_train_woe, y_train, selected)
    lgbm_model = train_lgbm(X_train, y_train, X_val, y_val, selected)

    save_selected_features(selected)

    # ── Quick sanity check on predictions ──
    lr_probs   = lr_model.predict_proba(X_val_woe)[:, 1]
    lgbm_probs = lgbm_model.predict_proba(X_val[selected])[:, 1]

    print(f"\n── Prediction sanity check ──")
    print(f"LR   predicted prob range: [{lr_probs.min():.4f}, {lr_probs.max():.4f}]")
    print(f"LGBM predicted prob range: [{lgbm_probs.min():.4f}, {lgbm_probs.max():.4f}]")
    print(f"LR   mean predicted prob:  {lr_probs.mean():.4f}")
    print(f"LGBM mean predicted prob:  {lgbm_probs.mean():.4f}")
    print(f"Actual default rate:       {y_val.mean():.4f}")

    print("\n[train] ✓ Both models trained and saved.")