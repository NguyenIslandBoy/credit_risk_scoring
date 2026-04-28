# Credit Risk Scoring — Probability of Default Model

![CI](https://github.com/NguyenIslandBoy/credit_risk_scoring/actions/workflows/ci.yml/badge.svg)

A production-quality credit scoring pipeline built on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset. Implements the two-model approach standard in retail credit risk: an interpretable **logistic regression scorecard** as the regulatory baseline and a **LightGBM challenger** model for performance benchmarking.

---

## Business Context

A lender's core challenge is estimating the probability that an applicant will default on a loan — the **Probability of Default (PD)**. This drives:

- **Credit decisions** — approve, decline, or adjust loan terms
- **Pricing** — interest rates commensurate with risk
- **Regulatory capital** — Basel III/IFRS9 require defensible, explainable PD models

Two competing objectives shape model design in practice:

| Objective | Favours |
|---|---|
| Predictive performance | LightGBM (non-linear, captures interactions) |
| Interpretability / regulatory compliance | Logistic regression scorecard (linear, auditable) |

This pipeline builds both and quantifies the trade-off.

---

## Results

| Model | AUC | Gini | KS | Avg Precision | PSI |
|---|---|---|---|---|---|
| Logistic Regression (Scorecard) | 0.666 | 0.331 | 0.245 | 0.144 | 0.0004 |
| LightGBM (Challenger) | 0.740 | 0.480 | 0.362 | 0.215 | 0.0012 |

**Metric interpretation:**
- **Gini** = 2 × AUC − 1. Primary metric in credit risk reporting. Gini > 0.30 is considered acceptable for retail credit; > 0.45 is strong.
- **KS Statistic** — maximum separation between cumulative default and non-default score distributions. KS > 0.30 is good in practice.
- **PSI** — Population Stability Index. Both models score < 0.01, confirming stable score distributions between train and validation sets (no distribution shift).
- The **Gini gap of ~0.15** between LR and LightGBM quantifies the cost of interpretability — a real business decision under regulatory constraints.

---

## Pipeline Architecture

```
credit_scoring/
├── src/
│   ├── data_loader.py         # Kaggle API download, CSV loading
│   ├── eda.py                 # Missing value profiling, target distribution,
│   │                          # feature correlations, categorical default rates
│   ├── preprocessing.py       # Missing value handling, anomaly fixes,
│   │                          # encoding, imputation, stratified split
│   ├── features.py            # WoE/IV feature selection, WoE encoding
│   │                          # with train-learned bin edges (no leakage)
│   ├── train.py               # Logistic regression + LightGBM training
│   ├── evaluate.py            # AUC, Gini, KS, PSI, ROC/KS/PR plots
│   └── explain.py             # SHAP TreeExplainer, beeswarm, waterfall,
│                              # dependence plots
├── outputs/
│   ├── plots/                 # All visualisations
│   ├── reports/               # IV ranking, imputation log, evaluation JSON
│   └── models/                # Serialised models + selected feature list
├── tests/
│   └── test_credit_risk.py    # 82 unit tests (pytest)
├── config.py                  # All thresholds and hyperparameters
├── main.py                    # End-to-end pipeline entry point
└── requirements.txt
```

---

## Methodology

### Feature Selection — Weight of Evidence / Information Value

WoE/IV is the industry-standard feature selection method for credit scorecards (Siddiqi, 2006). For each feature:

```
WoE_i  = ln(Distribution of Events_i / Distribution of Non-Events_i)
IV     = Σ (Dist. Events_i − Dist. Non-Events_i) × WoE_i
```

| IV Range | Predictive Strength |
|---|---|
| < 0.02 | Useless |
| 0.02 – 0.10 | Weak |
| 0.10 – 0.30 | Medium |
| 0.30 – 0.50 | Strong |
| > 0.50 | Suspicious — check for leakage |

13 features were selected from 152 after preprocessing. Top features by IV:

| Feature | IV | Strength |
|---|---|---|
| EXT_SOURCE_3 | 0.321 | Strong |
| EXT_SOURCE_2 | 0.293 | Medium |
| AMT_GOODS_PRICE | 0.102 | Medium |
| DAYS_EMPLOYED | 0.096 | Weak |
| DAYS_BIRTH | 0.078 | Weak |

**Important:** WoE bin edges are learned from training data and applied to validation using `pd.cut` (fixed boundaries). Recomputing quantiles on validation data (`pd.qcut`) would constitute data leakage and produce miscalibrated probabilities.

### Class Imbalance

The dataset has a 92/8 non-default/default split. Handled differently per model:
- **Logistic Regression** — no reweighting; threshold tuned at decision time (standard scorecard practice)
- **LightGBM** — `scale_pos_weight = 11.42` (ratio of non-defaults to defaults)

`class_weight="balanced"` was explicitly avoided for LR — it distorts probability calibration by internally reweighting to 50/50, producing predicted default rates of ~49% against an actual rate of 8%.

### WoE Encoding vs Raw Features

WoE encoding is applied to logistic regression only. LightGBM receives raw features because:
- Tree models find non-linear splits natively
- WoE forces binning of continuous features, destroying information that trees can exploit
- Applying WoE to LightGBM would reduce its performance advantage

---

## Key Findings

1. **External credit scores (EXT_SOURCE_2/3) are the dominant predictors** — consistent across both IV ranking and SHAP values. These are third-party bureau scores that aggregate prior credit behaviour.

2. **Employment duration (DAYS_EMPLOYED) is the 4th strongest predictor** — but contains a known anomaly: 365,243 placeholder values for unemployed applicants. Replacing these with NaN before imputation was critical; leaving them would corrupt the feature entirely.

3. **Loan size (AMT_GOODS_PRICE, AMT_CREDIT) ranks above demographic features** — applicants taking larger loans relative to income are higher risk. Regional variables (REGION_RATING_CLIENT) carry modest but non-zero predictive power.

4. **The interpretability cost is ~0.15 Gini** — LightGBM's non-linear modelling of feature interactions accounts for the gap over logistic regression.

---

## Limitations and Extensions

**Known limitations (intentional scope decisions):**
- Trained on 50,000 of 307,509 available rows — IV estimates and model performance would improve on the full dataset
- Auxiliary tables (`bureau.csv`, `previous_application.csv`) excluded — prior credit behaviour is a strong signal not captured here
- LR probabilities not recalibrated (Platt scaling) — would improve precision under imbalance

**Natural extensions:**
- Aggregate features from `bureau.csv`: number of prior credits, max days overdue
- Platt scaling for LR probability calibration
- Score-to-points conversion for a deployable points-based scorecard
- PSI monitoring in production across monthly score vintages

---

## Setup

```powershell
git clone https://github.com/NguyenIslandBoy/credit_risk_scoring
cd credit_scoring
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Place your `kaggle.json` at `C:\Users\<username>\.kaggle\kaggle.json` and accept the competition rules at [kaggle.com/competitions/home-credit-default-risk](https://www.kaggle.com/competitions/home-credit-default-risk/data).

```powershell
python main.py              # full pipeline (~50k rows, ~30s)
python main.py --nrows 10000   # quick test run
python main.py --skip-download # if data already downloaded
```

---

## References

- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley.
- Home Credit Group. (2018). *Home Credit Default Risk*. Kaggle.
- Basel Committee on Banking Supervision. *International Convergence of Capital Measurement and Capital Standards* (Basel II/III).