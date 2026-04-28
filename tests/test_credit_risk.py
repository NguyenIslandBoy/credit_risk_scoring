"""
tests/test_credit_risk.py
--------------------------
Unit tests for preprocessing.py, features.py, and evaluate.py.

All tests use synthetic DataFrames and arrays — no Kaggle data required.
Safe to run in CI with no data/ directory present.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    drop_high_missing,
    drop_near_zero_variance,
    fix_anomalous_values,
    encode_binary_categoricals,
    impute_missing,
    encode_categoricals,
    split_data,
)
from src.features import (
    calculate_woe_iv,
    select_features_by_iv,
    build_woe_encoder,
    apply_woe_encoding,
)
from src.evaluate import (
    gini,
    ks_statistic,
    compute_metrics,
    psi,
    interpret_psi,
)


# ===========================================================================
# Shared fixtures
# ===========================================================================

@pytest.fixture
def base_df():
    """Minimal clean DataFrame with TARGET and ID columns."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "SK_ID_CURR":   range(n),
        "TARGET":       np.random.randint(0, 2, n),
        "FEATURE_A":    np.random.randn(n),
        "FEATURE_B":    np.random.randn(n),
        "FEATURE_C":    np.random.randn(n),
    })


@pytest.fixture
def binary_probs():
    """Realistic binary classification predictions."""
    np.random.seed(0)
    y_true = np.array([0] * 180 + [1] * 20)
    y_prob = np.clip(
        np.where(y_true == 1,
                 np.random.beta(5, 2, len(y_true)),
                 np.random.beta(2, 5, len(y_true))),
        1e-6, 1 - 1e-6
    )
    return y_true, y_prob


# ===========================================================================
# preprocessing — drop_high_missing
# ===========================================================================

class TestDropHighMissing:

    def test_drops_column_above_threshold(self):
        df = pd.DataFrame({
            "TARGET": [0, 1, 0, 1, 0],
            "good":   [1, 2, 3, 4, 5],
            "bad":    [None, None, None, None, 1],  # 80% missing
        })
        result = drop_high_missing(df, threshold=0.40)
        assert "bad" not in result.columns

    def test_keeps_column_below_threshold(self):
        df = pd.DataFrame({
            "TARGET": [0, 1, 0, 1, 0],
            "ok":     [1, None, 3, 4, 5],  # 20% missing
        })
        result = drop_high_missing(df, threshold=0.40)
        assert "ok" in result.columns

    def test_never_drops_target(self):
        df = pd.DataFrame({
            "TARGET": [None, None, None, None, 1],  # 80% missing
        })
        result = drop_high_missing(df, threshold=0.40)
        assert "TARGET" in result.columns

    def test_never_drops_id(self):
        df = pd.DataFrame({
            "SK_ID_CURR": [None, None, None, None, 1],
            "TARGET":     [0, 1, 0, 1, 0],
        })
        result = drop_high_missing(df, threshold=0.40)
        assert "SK_ID_CURR" in result.columns

    def test_exact_threshold_not_dropped(self):
        # exactly 40% missing → kept (must be strictly greater to drop)
        df = pd.DataFrame({
            "TARGET": [0, 1, 0, 1, 0],
            "feat":   [None, None, 3, 4, 5],  # 40% missing
        })
        result = drop_high_missing(df, threshold=0.40)
        assert "feat" in result.columns

    def test_returns_dataframe(self):
        df = pd.DataFrame({"TARGET": [0, 1], "a": [1, 2]})
        result = drop_high_missing(df)
        assert isinstance(result, pd.DataFrame)


# ===========================================================================
# preprocessing — drop_near_zero_variance
# ===========================================================================

class TestDropNearZeroVariance:

    def test_drops_constant_column(self):
        df = pd.DataFrame({
            "TARGET":    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "constant":  [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "varied":    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        })
        result = drop_near_zero_variance(df, threshold=0.01)
        assert "constant" not in result.columns

    def test_keeps_varied_column(self):
        df = pd.DataFrame({
            "TARGET":  [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "varied":  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        })
        result = drop_near_zero_variance(df, threshold=0.01)
        assert "varied" in result.columns

    def test_never_drops_target(self):
        df = pd.DataFrame({
            "TARGET": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],  # 90% same
        })
        result = drop_near_zero_variance(df, threshold=0.01)
        assert "TARGET" in result.columns

    def test_never_drops_id(self):
        df = pd.DataFrame({
            "SK_ID_CURR": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "TARGET":     [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        })
        result = drop_near_zero_variance(df, threshold=0.01)
        assert "SK_ID_CURR" in result.columns

    def test_returns_dataframe(self):
        df = pd.DataFrame({"TARGET": [0, 1], "a": [1, 2]})
        assert isinstance(drop_near_zero_variance(df), pd.DataFrame)


# ===========================================================================
# preprocessing — fix_anomalous_values
# ===========================================================================

class TestFixAnomalousValues:

    def test_days_employed_anomaly_replaced_with_nan(self):
        df = pd.DataFrame({
            "TARGET":        [0, 1, 0],
            "DAYS_EMPLOYED": [365243, 1000, 500],
        })
        result = fix_anomalous_values(df)
        assert pd.isna(result["DAYS_EMPLOYED"].iloc[0])
        assert result["DAYS_EMPLOYED"].iloc[1] == 1000

    def test_days_employed_normal_values_unchanged(self):
        df = pd.DataFrame({
            "TARGET":        [0, 1],
            "DAYS_EMPLOYED": [1000, 2000],
        })
        result = fix_anomalous_values(df)
        assert result["DAYS_EMPLOYED"].iloc[0] == 1000

    def test_negative_days_converted_to_positive(self):
        df = pd.DataFrame({
            "TARGET":     [0, 1],
            "DAYS_BIRTH": [-12000, -8000],
        })
        result = fix_anomalous_values(df)
        assert (result["DAYS_BIRTH"] >= 0).all()

    def test_missing_days_employed_column_no_error(self):
        df = pd.DataFrame({
            "TARGET":    [0, 1],
            "FEATURE_A": [1.0, 2.0],
        })
        # Should not raise even if DAYS_EMPLOYED not present
        result = fix_anomalous_values(df)
        assert "FEATURE_A" in result.columns

    def test_multiple_anomaly_replacements(self):
        df = pd.DataFrame({
            "TARGET":        [0, 1, 0],
            "DAYS_EMPLOYED": [365243, 365243, 500],
        })
        result = fix_anomalous_values(df)
        assert result["DAYS_EMPLOYED"].isna().sum() == 2


# ===========================================================================
# preprocessing — encode_binary_categoricals
# ===========================================================================

class TestEncodeBinaryCategoricals:

    def test_binary_column_encoded_to_0_1(self):
        df = pd.DataFrame({
            "TARGET": [0, 1, 0, 1],
            "gender": ["M", "F", "M", "F"],
        })
        result = encode_binary_categoricals(df)
        assert set(result["gender"].unique()).issubset({0, 1})

    def test_high_cardinality_column_not_encoded(self):
        df = pd.DataFrame({
            "TARGET":  [0, 1, 0, 1],
            "country": ["UK", "US", "DE", "FR"],
        })
        result = encode_binary_categoricals(df)
        # pandas 3.x uses StringDtype, not object — check it was NOT numerically encoded
        assert not pd.api.types.is_integer_dtype(result["country"])

    def test_numeric_columns_untouched(self):
        df = pd.DataFrame({
            "TARGET": [0, 1, 0],
            "income": [50000.0, 60000.0, 70000.0],
        })
        result = encode_binary_categoricals(df)
        assert result["income"].dtype == float

    def test_returns_dataframe(self):
        df = pd.DataFrame({"TARGET": [0, 1], "cat": ["a", "b"]})
        assert isinstance(encode_binary_categoricals(df), pd.DataFrame)


# ===========================================================================
# preprocessing — impute_missing
# ===========================================================================

class TestImputeMissing:

    def test_numeric_nulls_filled(self):
        df = pd.DataFrame({
            "TARGET": [0, 1, 0, 1, 0],
            "feat":   [1.0, 2.0, None, 4.0, 5.0],
        })
        result = impute_missing(df)
        assert result["feat"].isna().sum() == 0

    def test_numeric_filled_with_median(self):
        df = pd.DataFrame({
            "TARGET": [0, 1, 0, 1, 0],
            "feat":   [1.0, 2.0, None, 4.0, 5.0],
        })
        expected_median = pd.Series([1.0, 2.0, 4.0, 5.0]).median()
        result = impute_missing(df)
        # The null was at index 2; check it was filled with median
        assert result["feat"].iloc[2] == pytest.approx(expected_median)

    def test_target_not_imputed(self):
        df = pd.DataFrame({
            "TARGET": [0, None, 0, 1, 0],
            "feat":   [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        result = impute_missing(df)
        # TARGET should still have the null (not in num_cols)
        assert result["TARGET"].isna().sum() == 1

    def test_no_nulls_unchanged(self):
        df = pd.DataFrame({
            "TARGET": [0, 1, 0],
            "feat":   [1.0, 2.0, 3.0],
        })
        result = impute_missing(df)
        pd.testing.assert_series_equal(result["feat"], df["feat"])

    def test_returns_dataframe(self):
        df = pd.DataFrame({"TARGET": [0, 1], "a": [1.0, None]})
        assert isinstance(impute_missing(df), pd.DataFrame)


# ===========================================================================
# preprocessing — encode_categoricals
# ===========================================================================

class TestEncodeCategoricals:

    def test_object_columns_removed(self):
        df = pd.DataFrame({
            "TARGET":   [0, 1, 0, 1],
            "cat_col":  ["a", "b", "c", "a"],
        })
        result = encode_categoricals(df)
        remaining_obj = result.select_dtypes(include=["object"]).columns.tolist()
        assert len(remaining_obj) == 0

    def test_output_columns_increase(self):
        df = pd.DataFrame({
            "TARGET":   [0, 1, 0, 1],
            "cat_col":  ["a", "b", "c", "a"],
            "num_col":  [1.0, 2.0, 3.0, 4.0],
        })
        result = encode_categoricals(df)
        assert result.shape[1] > df.shape[1]

    def test_no_categoricals_unchanged(self):
        df = pd.DataFrame({
            "TARGET": [0, 1, 0],
            "feat":   [1.0, 2.0, 3.0],
        })
        result = encode_categoricals(df)
        assert result.shape == df.shape

    def test_returns_dataframe(self):
        df = pd.DataFrame({"TARGET": [0, 1], "a": ["x", "y"]})
        assert isinstance(encode_categoricals(df), pd.DataFrame)


# ===========================================================================
# preprocessing — split_data
# ===========================================================================

class TestSplitData:

    def test_output_shapes_correct(self, base_df):
        X_train, X_val, y_train, y_val = split_data(base_df)
        total = len(X_train) + len(X_val)
        assert total == len(base_df)

    def test_target_not_in_X(self, base_df):
        X_train, X_val, y_train, y_val = split_data(base_df)
        assert "TARGET" not in X_train.columns
        assert "TARGET" not in X_val.columns

    def test_id_not_in_X(self, base_df):
        X_train, X_val, y_train, y_val = split_data(base_df)
        assert "SK_ID_CURR" not in X_train.columns

    def test_y_is_series(self, base_df):
        X_train, X_val, y_train, y_val = split_data(base_df)
        assert isinstance(y_train, pd.Series)
        assert isinstance(y_val, pd.Series)

    def test_stratification_preserves_class_ratio(self, base_df):
        X_train, X_val, y_train, y_val = split_data(base_df)
        train_rate = y_train.mean()
        val_rate = y_val.mean()
        # Rates should be within 5 percentage points of each other
        assert abs(train_rate - val_rate) < 0.05

    def test_val_size_approximately_correct(self, base_df):
        X_train, X_val, y_train, y_val = split_data(base_df)
        val_ratio = len(X_val) / len(base_df)
        assert abs(val_ratio - 0.20) < 0.02


# ===========================================================================
# features — calculate_woe_iv
# ===========================================================================

class TestCalculateWoeIv:

    def _make_df(self, n=500):
        np.random.seed(42)
        df = pd.DataFrame({
            "TARGET":  np.random.randint(0, 2, n),
            "feature": np.random.randn(n),
        })
        return df

    def test_returns_tuple(self):
        df = self._make_df()
        result = calculate_woe_iv(df, "feature")
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_woe_df_has_expected_columns(self):
        df = self._make_df()
        woe_df, iv = calculate_woe_iv(df, "feature")
        expected = {"feature", "bin", "events", "nonevents",
                    "dist_events", "dist_nonevents", "woe", "iv"}
        assert expected.issubset(set(woe_df.columns))

    def test_iv_is_scalar_float(self):
        df = self._make_df()
        _, iv = calculate_woe_iv(df, "feature")
        assert isinstance(iv, float)

    def test_iv_non_negative(self):
        df = self._make_df()
        _, iv = calculate_woe_iv(df, "feature")
        assert iv >= 0

    def test_all_events_returns_zero_iv(self):
        df = pd.DataFrame({
            "TARGET":  [1, 1, 1, 1, 1],
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        _, iv = calculate_woe_iv(df, "feature")
        assert iv == 0.0

    def test_all_nonevents_returns_zero_iv(self):
        df = pd.DataFrame({
            "TARGET":  [0, 0, 0, 0, 0],
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        _, iv = calculate_woe_iv(df, "feature")
        assert iv == 0.0

    def test_perfect_separator_high_iv(self):
        # Feature perfectly separates classes → should have high IV
        df = pd.DataFrame({
            "TARGET":  [0] * 100 + [1] * 100,
            "feature": list(range(100)) + list(range(200, 300)),
        })
        _, iv = calculate_woe_iv(df, "feature", bins=5)
        assert iv > 0.3

    def test_categorical_feature_handled(self):
        df = pd.DataFrame({
            "TARGET":  [0, 1, 0, 1, 0, 1],
            "feature": ["a", "b", "a", "b", "a", "b"],
        })
        woe_df, iv = calculate_woe_iv(df, "feature")
        assert not woe_df.empty

    def test_dist_events_sums_to_one(self):
        df = self._make_df()
        woe_df, _ = calculate_woe_iv(df, "feature")
        assert woe_df["dist_events"].sum() == pytest.approx(1.0, abs=1e-6)

    def test_dist_nonevents_sums_to_one(self):
        df = self._make_df()
        woe_df, _ = calculate_woe_iv(df, "feature")
        assert woe_df["dist_nonevents"].sum() == pytest.approx(1.0, abs=1e-6)


# ===========================================================================
# features — select_features_by_iv
# ===========================================================================

class TestSelectFeaturesByIv:

    def _make_iv_df(self, ivs):
        return pd.DataFrame({
            "feature": [f"feat_{i}" for i in range(len(ivs))],
            "iv": ivs,
        })

    def test_excludes_useless_features(self):
        iv_df = self._make_iv_df([0.01, 0.15, 0.30])
        selected = select_features_by_iv(iv_df, weak_threshold=0.02, strong_threshold=0.50)
        assert "feat_0" not in selected  # IV=0.01 < 0.02

    def test_excludes_suspicious_features(self):
        iv_df = self._make_iv_df([0.10, 0.60])
        selected = select_features_by_iv(iv_df, weak_threshold=0.02, strong_threshold=0.50)
        assert "feat_1" not in selected  # IV=0.60 > 0.50

    def test_includes_valid_features(self):
        iv_df = self._make_iv_df([0.05, 0.15, 0.35])
        selected = select_features_by_iv(iv_df, weak_threshold=0.02, strong_threshold=0.50)
        assert "feat_0" in selected
        assert "feat_1" in selected
        assert "feat_2" in selected

    def test_returns_list(self):
        iv_df = self._make_iv_df([0.10])
        result = select_features_by_iv(iv_df)
        assert isinstance(result, list)

    def test_empty_when_all_useless(self):
        iv_df = self._make_iv_df([0.001, 0.005])
        selected = select_features_by_iv(iv_df, weak_threshold=0.02, strong_threshold=0.50)
        assert selected == []

    def test_boundary_weak_threshold_included(self):
        iv_df = self._make_iv_df([0.02])  # exactly at threshold
        selected = select_features_by_iv(iv_df, weak_threshold=0.02, strong_threshold=0.50)
        assert "feat_0" in selected

    def test_boundary_strong_threshold_included(self):
        iv_df = self._make_iv_df([0.50])  # exactly at strong threshold
        selected = select_features_by_iv(iv_df, weak_threshold=0.02, strong_threshold=0.50)
        assert "feat_0" in selected


# ===========================================================================
# features — build_woe_encoder and apply_woe_encoding
# ===========================================================================

class TestWoeEncoding:

    def _make_train(self, n=300):
        np.random.seed(7)
        return (
            pd.DataFrame({
                "feat_a": np.random.randn(n),
                "feat_b": np.random.randn(n),
            }),
            pd.Series(np.random.randint(0, 2, n), name="TARGET"),
        )

    def test_encoder_keys_match_selected_features(self):
        X_train, y_train = self._make_train()
        selected = ["feat_a", "feat_b"]
        encoder = build_woe_encoder(X_train, y_train, selected)
        assert set(encoder.keys()) == set(selected)

    def test_encoder_has_edges_and_woe_map(self):
        X_train, y_train = self._make_train()
        encoder = build_woe_encoder(X_train, y_train, ["feat_a"])
        assert "edges" in encoder["feat_a"]
        assert "woe_map" in encoder["feat_a"]

    def test_apply_woe_returns_dataframe(self):
        X_train, y_train = self._make_train()
        encoder = build_woe_encoder(X_train, y_train, ["feat_a"])
        result = apply_woe_encoding(X_train, encoder)
        assert isinstance(result, pd.DataFrame)

    def test_apply_woe_no_nulls_in_encoded_columns(self):
        X_train, y_train = self._make_train()
        selected = ["feat_a", "feat_b"]
        encoder = build_woe_encoder(X_train, y_train, selected)
        result = apply_woe_encoding(X_train, encoder)
        assert result[selected].isna().sum().sum() == 0

    def test_apply_woe_to_val_uses_train_edges(self):
        """Validation encoding must use train edges — not recompute on val."""
        X_train, y_train = self._make_train()
        X_val = pd.DataFrame({
            "feat_a": np.random.randn(50) * 2,  # different distribution
        })
        encoder = build_woe_encoder(X_train, y_train, ["feat_a"])
        # Should not raise even with out-of-distribution values
        result = apply_woe_encoding(X_val, encoder)
        assert "feat_a" in result.columns

    def test_unseen_bins_filled_with_zero(self):
        """Unseen bins at apply time → neutral WoE of 0."""
        X_train = pd.DataFrame({"feat": [1.0, 2.0, 3.0, 4.0, 5.0]})
        y_train = pd.Series([0, 1, 0, 1, 0])
        encoder = build_woe_encoder(X_train, y_train, ["feat"])
        # Extreme value unlikely to match any training bin
        X_new = pd.DataFrame({"feat": [1e10]})
        result = apply_woe_encoding(X_new, encoder)
        assert result["feat"].iloc[0] == pytest.approx(0.0)

    def test_column_not_in_encoder_ignored(self):
        X_train, y_train = self._make_train()
        encoder = build_woe_encoder(X_train, y_train, ["feat_a"])
        X_extra = X_train.copy()
        X_extra["extra_col"] = 99
        result = apply_woe_encoding(X_extra, encoder)
        # extra_col not in encoder — should pass through untouched
        assert "extra_col" in result.columns


# ===========================================================================
# evaluate — gini
# ===========================================================================

class TestGini:

    def test_perfect_classifier_gini_is_one(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])
        assert gini(y_true, y_prob) == pytest.approx(1.0)

    def test_random_classifier_gini_near_zero(self):
        np.random.seed(42)
        y_true = np.array([0, 1] * 500)
        y_prob = np.random.uniform(0, 1, 1000)
        g = gini(y_true, y_prob)
        assert abs(g) < 0.15  # random should be near 0

    def test_gini_equals_2_auc_minus_1(self, binary_probs):
        from sklearn.metrics import roc_auc_score
        y_true, y_prob = binary_probs
        expected = 2 * roc_auc_score(y_true, y_prob) - 1
        assert gini(y_true, y_prob) == pytest.approx(expected)

    def test_gini_range(self, binary_probs):
        y_true, y_prob = binary_probs
        g = gini(y_true, y_prob)
        assert -1.0 <= g <= 1.0


# ===========================================================================
# evaluate — ks_statistic
# ===========================================================================

class TestKsStatistic:

    def test_perfect_separation_ks_is_one(self):
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        ks = ks_statistic(y_true, y_prob)
        assert ks == pytest.approx(1.0)

    def test_ks_between_0_and_1(self, binary_probs):
        y_true, y_prob = binary_probs
        ks = ks_statistic(y_true, y_prob)
        assert 0.0 <= ks <= 1.0

    def test_ks_positive_for_good_model(self, binary_probs):
        y_true, y_prob = binary_probs
        ks = ks_statistic(y_true, y_prob)
        assert ks > 0.1  # fixture has meaningful separation

    def test_ks_returns_float(self, binary_probs):
        y_true, y_prob = binary_probs
        assert isinstance(ks_statistic(y_true, y_prob), float)


# ===========================================================================
# evaluate — compute_metrics
# ===========================================================================

class TestComputeMetrics:

    def test_returns_dict_with_expected_keys(self, binary_probs):
        y_true, y_prob = binary_probs
        result = compute_metrics(y_true, y_prob, "test_model")
        expected_keys = {"model", "auc_roc", "gini", "ks_statistic", "avg_precision"}
        assert expected_keys == set(result.keys())

    def test_model_name_preserved(self, binary_probs):
        y_true, y_prob = binary_probs
        result = compute_metrics(y_true, y_prob, "MyModel")
        assert result["model"] == "MyModel"

    def test_auc_between_0_and_1(self, binary_probs):
        y_true, y_prob = binary_probs
        result = compute_metrics(y_true, y_prob)
        assert 0.0 <= result["auc_roc"] <= 1.0

    def test_gini_consistent_with_auc(self, binary_probs):
        y_true, y_prob = binary_probs
        result = compute_metrics(y_true, y_prob)
        # gini and auc_roc are each rounded independently to 4dp, so
        # round(2*auc - 1, 4) may differ from round(2*round(auc,4) - 1, 4) by 1e-4
        expected_gini = round(2 * result["auc_roc"] - 1, 4)
        assert result["gini"] == pytest.approx(expected_gini, abs=1e-3)

    def test_metrics_are_rounded_to_4dp(self, binary_probs):
        y_true, y_prob = binary_probs
        result = compute_metrics(y_true, y_prob)
        for key in ["auc_roc", "gini", "ks_statistic", "avg_precision"]:
            val = result[key]
            assert val == round(val, 4)


# ===========================================================================
# evaluate — psi
# ===========================================================================

class TestPsi:

    def test_identical_distributions_psi_near_zero(self):
        np.random.seed(0)
        probs = np.random.beta(2, 5, 1000)
        result = psi(probs, probs.copy())
        assert result < 0.01

    def test_very_different_distributions_psi_high(self):
        np.random.seed(0)
        train = np.random.beta(2, 8, 1000)  # concentrated near 0
        val   = np.random.beta(8, 2, 1000)  # concentrated near 1
        result = psi(train, val)
        assert result > 0.25

    def test_psi_returns_float(self):
        probs = np.random.uniform(0, 1, 100)
        assert isinstance(psi(probs, probs), float)

    def test_psi_non_negative(self):
        np.random.seed(1)
        a = np.random.beta(3, 5, 500)
        b = np.random.beta(3, 6, 500)
        assert psi(a, b) >= 0


# ===========================================================================
# evaluate — interpret_psi
# ===========================================================================

class TestInterpretPsi:

    def test_stable_below_010(self):
        assert "Stable" in interpret_psi(0.05)

    def test_moderate_between_010_and_025(self):
        assert "Moderate" in interpret_psi(0.15)

    def test_significant_above_025(self):
        assert "Significant" in interpret_psi(0.30)

    def test_boundary_010_is_moderate(self):
        assert "Moderate" in interpret_psi(0.10)

    def test_boundary_025_is_significant(self):
        assert "Significant" in interpret_psi(0.25)

    def test_returns_string(self):
        assert isinstance(interpret_psi(0.05), str)