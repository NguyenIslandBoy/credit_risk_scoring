"""
preprocessing.py
Cleans and prepares the raw application data for WoE/IV and modelling.

Steps:
    1. Drop ID column
    2. Drop columns exceeding missing threshold
    3. Drop near-zero variance columns
    4. Domain-specific fixes (anomalous values known in this dataset)
    5. Encode binary categoricals
    6. Impute remaining missing values
    7. Train/validation split
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    TARGET_COL, ID_COL, RANDOM_STATE, TEST_SIZE,
    MISSING_DROP_THRESHOLD, NEAR_ZERO_VAR_THRESHOLD,
    REPORTS_DIR,
)


# ── 1. Drop high-missing columns ──────────────────────────────────────────────
def drop_high_missing(df: pd.DataFrame, threshold: float = MISSING_DROP_THRESHOLD) -> pd.DataFrame:
    missing_rate = df.isnull().mean()
    cols_to_drop = missing_rate[missing_rate > threshold].index.tolist()
    # Never drop target or ID
    cols_to_drop = [c for c in cols_to_drop if c not in [TARGET_COL, ID_COL]]
    df = df.drop(columns=cols_to_drop)
    print(f"[preprocessing] Dropped {len(cols_to_drop)} columns (>{threshold*100:.0f}% missing).")
    return df


# ── 2. Drop near-zero variance columns ───────────────────────────────────────
def drop_near_zero_variance(df: pd.DataFrame, threshold: float = NEAR_ZERO_VAR_THRESHOLD) -> pd.DataFrame:
    cols_to_drop = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col in [TARGET_COL, ID_COL]:
            continue
        top_freq = df[col].value_counts(normalize=True).iloc[0]
        if top_freq >= (1 - threshold):
            cols_to_drop.append(col)
    df = df.drop(columns=cols_to_drop)
    print(f"[preprocessing] Dropped {len(cols_to_drop)} near-zero variance columns.")
    return df


# ── 3. Domain-specific fixes ──────────────────────────────────────────────────
def fix_anomalous_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Known anomalies in this dataset:
    - DAYS_EMPLOYED: some entries are 365243 (a placeholder for 'not employed').
      Replace with NaN so imputation handles it correctly.
    - DAYS_BIRTH, DAYS_REGISTRATION etc. are negative (days before application).
      Convert to positive for interpretability.
    """
    if "DAYS_EMPLOYED" in df.columns:
        anomaly_count = (df["DAYS_EMPLOYED"] == 365243).sum()
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
        print(f"[preprocessing] DAYS_EMPLOYED: replaced {anomaly_count:,} anomalous values with NaN.")

    # Convert negative day columns to positive (magnitude = days before application)
    day_cols = [c for c in df.columns if c.startswith("DAYS_")]
    for col in day_cols:
        if col in df.columns and df[col].lt(0).any():
            df[col] = df[col].abs()

    print(f"[preprocessing] Converted {len(day_cols)} DAYS_* columns to positive values.")
    return df


# ── 4. Encode binary categoricals ────────────────────────────────────────────
def encode_binary_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label-encode columns with exactly 2 unique non-null values.
    Leaves higher-cardinality categoricals for WoE encoding downstream.
    """
    cat_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
    binary_encoded = []
    for col in cat_cols:
        unique_vals = df[col].dropna().unique()
        if len(unique_vals) == 2:
            mapping = {val: i for i, val in enumerate(sorted(unique_vals))}
            df[col] = df[col].map(mapping)
            binary_encoded.append(col)

    print(f"[preprocessing] Binary-encoded {len(binary_encoded)} columns: {binary_encoded}")
    return df


# ── 5. Impute missing values ──────────────────────────────────────────────────
def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Numeric  → median imputation
    Categorical → mode imputation
    Records imputation values for reproducibility.
    """
    imputation_log = {}

    # Numeric
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c not in [TARGET_COL, ID_COL]]
    for col in num_cols:
        if df[col].isnull().any():
            fill_val = df[col].median()
            df[col] = df[col].fillna(fill_val)
            imputation_log[col] = {"method": "median", "value": fill_val}

    # Categorical
    cat_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
    for col in cat_cols:
        if df[col].isnull().any():
            fill_val = df[col].mode()[0]
            df[col] = df[col].fillna(fill_val)
            imputation_log[col] = {"method": "mode", "value": fill_val}

    # Save log
    log_df = pd.DataFrame(imputation_log).T
    log_df.to_csv(REPORTS_DIR / "imputation_log.csv")
    print(f"[preprocessing] Imputed {len(imputation_log)} columns. Log saved.")

    return df


# ── 6. One-hot encode remaining categoricals ─────────────────────────────────
def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode remaining string/object columns (high cardinality).
    drop_first=True avoids dummy variable trap.
    """
    cat_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
    if not cat_cols:
        print("[preprocessing] No remaining categorical columns to encode.")
        return df

    before = df.shape[1]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    after = df.shape[1]
    print(f"[preprocessing] One-hot encoded {len(cat_cols)} columns: {before} → {after} total columns.")
    return df


# ── 7. Train / validation split ───────────────────────────────────────────────
def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified split to preserve class imbalance ratio in both sets.
    Drops ID column before splitting.
    """
    df = df.drop(columns=[ID_COL], errors="ignore")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"[preprocessing] Train: {X_train.shape[0]:,} rows | Val: {X_val.shape[0]:,} rows")
    print(f"[preprocessing] Train default rate: {y_train.mean():.4f} | Val: {y_val.mean():.4f}")
    return X_train, X_val, y_train, y_val


# ── Full pipeline ─────────────────────────────────────────────────────────────
def run_preprocessing(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    End-to-end preprocessing pipeline.
    Returns X_train, X_val, y_train, y_val.
    """
    print(f"\n[preprocessing] Input shape: {df.shape}")
    df = drop_high_missing(df)
    df = drop_near_zero_variance(df)
    df = fix_anomalous_values(df)
    df = encode_binary_categoricals(df)
    df = impute_missing(df)
    df = encode_categoricals(df)
    print(f"[preprocessing] Output shape before split: {df.shape}")
    return split_data(df)


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import load_train

    df = load_train(nrows=50_000)
    X_train, X_val, y_train, y_val = run_preprocessing(df)

    print("\n── Final shapes ──")
    print(f"X_train: {X_train.shape}")
    print(f"X_val:   {X_val.shape}")
    print(f"y_train default rate: {y_train.mean():.4f}")
    print(f"y_val   default rate: {y_val.mean():.4f}")

    print("\n── Sample columns ──")
    print(list(X_train.columns[:10]))

    # Confirm no missing values remain
    assert X_train.isnull().sum().sum() == 0, "Missing values remain in X_train!"
    assert X_val.isnull().sum().sum() == 0,   "Missing values remain in X_val!"
    print("\n[preprocessing] ✓ No missing values in train or val sets.")