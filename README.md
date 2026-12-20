# DeepCSAT - E-Commerce Customer Satisfaction Prediction Using ANN

Predicting pre-survey customer satisfaction scores (CSAT 1 to 5) for e-commerce support interactions using a leak-free, reproducible PyTorch Artificial Neural Network (ANN) pipeline.

**Metadata:** `Domain: E-Commerce Customer Support (Multiclass Classification)` | `Framework: PyTorch + scikit-learn` | `Split: Stratified 70/15/15 (Train/Val/Test)` | `Status: Final Capstone Notebook Executed`

Repository: https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction.git

---

## Quick Navigation

- [Executive Summary](#executive-summary)
- [Prediction Scope and Leakage Guardrails](#prediction-scope-and-leakage-guardrails)
- [System Architecture](#system-architecture)
- [Key EDA and Statistical Takeaways](#key-eda-and-statistical-takeaways)
- [Model Design and Training Highlights](#model-design-and-training-highlights)
- [Quickstart](#quickstart)
- [Artifacts, Testing and Submission Notes](#artifacts-testing-and-submission-notes)
- [Limitations, Roadmap and Author](#limitations-roadmap-and-author)

---

## Executive Summary

DeepCSAT addresses customer satisfaction (CSAT) scoring for Shopzilla e-commerce support tickets across approximately **85,907 records and 20 columns**. Instead of waiting for post-interaction survey responses, the system estimates likely CSAT ratings (1 to 5) immediately after a support interaction concludes, enabling support operations teams to prioritize high-risk queues proactively.

The project enforces strict temporal leakage prevention, compares three progressively more expressive model families on a stratified **70/15/15** train/validation/test split, and centers on a PyTorch ANN (`DeepCSATNet`) packaged with six lightweight deployment artifacts under `artifacts/deepcsat_ann/`.

> **Important:** Do not commit raw PII or large raw CSV datasets to Git. Keep local datasets under `data/raw/` ignored by `.gitignore` and use Google Drive or controlled storage for team/reviewer access.

---

## Prediction Scope and Leakage Guardrails

**Primary prediction scenario:**

> Predict the customer's likely CSAT score (1 to 5) **after** the support interaction is completed, **before** the customer submits the satisfaction survey.

| Feature / Field Group | Handling in Primary Pipeline | Rationale |
|---|---|---|
| `Customer Remarks` | **Excluded** (post-hoc EDA only) | Written feedback is collected with the survey response; retained only for retrospective EDA (e.g., Chart 4, Chart 9, Hypothesis 3). |
| `Survey_response_Date` | **Excluded** | Post-interaction survey submission timestamp; unavailable before survey submission. |
| `survey_lag_hr` | **Excluded** | Derived directly from `Survey_response_Date` (temporal leakage). |
| `has_remarks` | **Excluded** | Derived directly from `Customer Remarks` (temporal leakage). |
| `Unique id` | **Excluded** | Unique row identifier; zero generalization value. |
| `Order_id` | **Excluded** | High-cardinality order identifier; risks memorization and overfitting. |
| `connected_handling_time` | **Excluded** (conditional rule) | Missing in approximately 99.7% of records (85,665 / 85,907). |
| `Item_price` | **Conditional retention** | Retained only when pre-survey availability is documented; paired with `has_item_price` missingness flag and training-only median imputation. |
| `Issue_reported at`, `issue_responded`, `order_date_time` | **Validated deltas + flags** | Negative or invalid deltas are set to `NaN` (not silently clipped) and accompanied by explicit anomaly/missingness indicators. |
| `channel_name`, `category`, `Sub-category`, `Product_category`, `Tenure Bucket`, `Agent Shift`, `Manager` | **Retained** | Operational support metadata available at interaction time; missing values mapped to `"Unknown"`. |

*Note:* The CSV export alone does not prove exact database write timestamps for every field. Operational availability assumptions are documented explicitly in the notebook and `artifacts/deepcsat_ann/README.md`.

---

## System Architecture

### Primary Inference Flow (No Text / No Leakage)

```text
+-------------+     +------------------------+     +----------------------+     +--------------------+     +--------------------------+
|  Raw Ticket | --> | build_features()       | --> | preprocessor.joblib  | --> | DeepCSATNet        | --> | Predicted CSAT (1 to 5)  |
|  Metadata   |     | (features.py)          |     | Impute/Scale/OHE     |     | (model.pt, PyTorch)|     | + 5 Class Probabilities  |
+-------------+     | Excludes remarks, IDs, |     | Fit on train split   |     | 256 -> 128 -> 5    |     +--------------------------+
                    | survey timestamps      |     | only (110 features)  |     | BatchNorm+SiLU+DO  |
                    +------------------------+     +----------------------+     +--------------------+
```

### Repository Tree (Actual Files)

```text
.
|-- README.md
|-- artifacts/
|   `-- deepcsat_ann/
|       |-- README.md
|       |-- config.json
|       |-- feature_schema.json
|       |-- features.py
|       |-- model.pt
|       `-- preprocessor.joblib
|-- data/
|   `-- raw/
|       `-- eCommerce_Customer_support_data.csv
`-- notebooks/
    |-- DeepCSAT_Ecommerce_CSAT_Prediction_ANN.ipynb
    |-- DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.ipynb
    `-- DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.pdf
```

---

## Key EDA and Statistical Takeaways

- **Dataset size:** 85,907 rows and 20 columns, with 0 exact duplicate rows and 0 duplicate `Unique id` values.
- **Severe class imbalance:** Score 5 dominates with 59,617 tickets (69.40%). Scores 1 (11,230; 13.07%) and 4 (11,219; 13.06%) form secondary clusters, while scores 2 (1,283; 1.49%) and 3 (2,558; 2.98%) are rare (mean 4.2422, median 5.00, skew -1.6708).
- **Channel patterns:** Inbound carries the bulk of volume (68,142 tickets; mean CSAT 4.2514), Outcall averages 4.2699 (14,742 tickets), and Email trails at 3.8991 (3,023 tickets).
- **Shift and tenure variation:** Morning shifts record the lowest mean CSAT (4.1895) while Split shifts lead (4.4274). Agents in On Job Training average 4.1452 compared with 4.3465 for the 61-90 day tenure bucket.
- **Timestamp quality:** `response_time_min` contains 3,128 negative values, 2,448 zero values, and ranges from -1,437 to 5,758 minutes. `order_date_time` has 68,693 missing values (79.96%).
- **Hypothesis test highlights (all alpha = 0.05; associations are non-causal):**
  - **H1 (Spearman, `Item_price` vs `CSAT Score`):** n = 17,206, rho = -0.0927, p = 3.5689e-34 (Reject H0; very weak practical monotonic link).
  - **H2 (Right-tailed proportion z-test, `CSAT >= 4` > 50%):** 70,836 / 85,907 (82.46%), z = 250.1197, p below floating-point precision (Reject H0).
  - **H3 (Mann-Whitney U, retrospective post-hoc EDA only):** With remarks n = 28,742 (mean 4.0732) vs without remarks n = 57,165 (mean 4.3271), U = 788,843,810.0, p = 1.0618e-31 (Reject H0). Not used as a pre-survey predictive feature.

### Final 70/15/15 Held-Out Test Metrics

Metrics below are extracted from the executed final notebook (`notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.ipynb`, split: 60,134 train / 12,886 validation / 12,887 test). Earlier reference figures from the pre-correction notebook (e.g., Logistic Regression Macro F1 ~0.2703, HistGBM Macro F1 ~0.2548, ANN Macro F1 ~0.2559) are **non-final historical benchmarks** because they predated strict leakage removal and the 70/15/15 split.

| Model | Accuracy | Macro F1 | Weighted F1 | Balanced Accuracy | Ordinal MAE Hard (1-5) | Ordinal MAE Expected (1-5) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Tuned, C=3.0) | 0.3976 | 0.2271 | 0.4674 | 0.2789 | 1.3758 | 1.6410 |
| HistGradientBoosting (Tuned) | 0.6968 | 0.1904 | 0.5864 | 0.2131 | 0.7481 | 0.9753 |
| DeepCSAT ANN (Unweighted) | 0.6934 | 0.2042 | 0.5942 | 0.2215 | 0.7655 | 1.0094 |
| DeepCSAT ANN (Weighted) | 0.4328 | 0.2362 | 0.4905 | 0.2744 | 1.3337 | 1.6157 |

*Metric note:* Hard-label Ordinal MAE uses `mean_absolute_error(y_true_1_to_5, y_pred_0_to_4 + 1)`. Expected-rating MAE uses `mean_absolute_error(y_true_1_to_5, sum(k * p_k for k in 1..5))`. Both are measured on the original 1 to 5 rating scale.

---

## Model Design and Training Highlights

1. **Logistic Regression Baseline:** Class-weighted linear multiclass model tuned across regularization strengths `C` using **validation** Macro F1 only. Provides an interpretable baseline across 110 encoded features.
2. **HistGradientBoostingClassifier Benchmark:** Tree-based gradient boosting model capturing nonlinear interactions across numeric lags and categorical encodings. Tuned over `max_leaf_nodes`, `l2_regularization`, and `learning_rate` on **validation** Macro F1.
3. **DeepCSAT PyTorch ANN (Central Capstone Model):**
   - **Architecture:** `in_dim (110) -> Linear(256) -> BatchNorm1d -> SiLU -> Dropout(0.35) -> Linear(128) -> BatchNorm1d -> SiLU -> Dropout(0.25) -> Linear(5)`.
   - **Optimization:** `AdamW` optimizer with `ReduceLROnPlateau` learning-rate scheduler monitoring validation Macro F1.
   - **Regularization and stopping:** Early stopping on validation Macro F1 with best-checkpoint restoration (never touches test labels).
   - **Imbalance study:** Direct comparison of unweighted vs class-weighted `nn.CrossEntropyLoss(weight=class_weights)` computed strictly from training labels (`class 0..4` mapped to `CSAT 1..5`). Class-weighted ANN achieved higher Macro F1 (`0.2362` vs `0.2042`) and Balanced Accuracy (`0.2744` vs `0.2215`), while the unweighted variant achieved higher raw Accuracy (`0.6934`) and lower Ordinal MAE (`0.7655` hard / `1.0094` expected).
   - **Interpretability:** Validation permutation importance (Macro F1) paired with ANN input-gradient sensitivity for CSAT Score 1 (clearly framed as sensitivity analysis, not causal importance).

---

## Quickstart

### 1. Google Colab Setup

1. Open [notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.ipynb](notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.ipynb) in Google Colab.
2. Upload `eCommerce_Customer_support_data.csv` to Google Drive (or use the built-in manual upload prompt) and set `DATA_PATH` if needed.
3. Upload `artifacts/deepcsat_ann/features.py` into the runtime alongside the notebook (or clone this repository).
4. Run all cells top to bottom. No external unverified GitHub raw URL is required.

### 2. Local Environment Setup (`.venv`)

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install numpy pandas scipy statsmodels matplotlib seaborn scikit-learn torch joblib jupyter nbconvert
```

### 3. Verify Deployment Artifacts

```bash
python -c "from pathlib import Path; p=Path('artifacts/deepcsat_ann'); print(sorted(f.name for f in p.iterdir() if f.is_file()))"
```

Expected output:

```text
['README.md', 'config.json', 'feature_schema.json', 'features.py', 'model.pt', 'preprocessor.joblib']
```

### 4. Streamlit Launch Command (Optional Local App)

If a Streamlit front-end script (for example `app/streamlit_app.py`) is added in a future branch, launch it locally with:

```bash
streamlit run app/streamlit_app.py
```

*(No Streamlit app script is included in the current repository tree.)*

---

## Artifacts, Testing and Submission Notes

### Six Deployment Artifacts (`artifacts/deepcsat_ann/`)

| File | Purpose |
|---|---|
| [model.pt](artifacts/deepcsat_ann/model.pt) | Trained PyTorch `DeepCSATNet` state dict weights. |
| [config.json](artifacts/deepcsat_ann/config.json) | Model architecture, training hyperparameters, class mapping, split sizes, and test metrics. |
| [preprocessor.joblib](artifacts/deepcsat_ann/preprocessor.joblib) | Fitted scikit-learn `ColumnTransformer` (median imputer, `StandardScaler`, `OneHotEncoder`) fit on training data only. |
| [feature_schema.json](artifacts/deepcsat_ann/feature_schema.json) | Primary numeric/categorical feature order, raw input columns used, and prohibited leakage exclusions. |
| [features.py](artifacts/deepcsat_ann/features.py) | Reusable `build_features(raw_input)` function enforcing identical training and inference rules. |
| [README.md](artifacts/deepcsat_ann/README.md) | Artifact usage guide, inference flow, leakage exclusions, and known limitations. |

### Save/Reload Verification and Planned Tests

- **Verified in final notebook:** Reloading `model.pt`, `config.json`, and `preprocessor.joblib` and running `build_features()` on 25 raw held-out test rows matched in-memory predictions exactly (`max_abs_prob_diff = 0.00000000e+00`, `predictions_match = True`).
- **Planned tests for production hardening:**
  - Unit tests verifying `build_features()` rejects/ignores prohibited post-survey columns.
  - Schema validation tests for unseen categories, all-null optional fields, and negative timestamps.
  - Batch vs single-record inference latency and output probability normalization checks (`sum == 1.0`).

### Submission and Visual Assets Notes

- **Notebook deliverable:** [notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.ipynb](notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.ipynb) (original draft preserved at [notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN.ipynb](notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN.ipynb)).
- **PDF export:** [notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.pdf](notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.pdf).
- **Google Drive submission note:** When submitting large notebooks, PDFs, or datasets through Google Drive, verify sharing permissions ("Anyone with the link - Viewer") before final submission.
- **Optional visual assets:** To showcase key figures on GitHub without inflating notebook previews, up to 1 to 3 exported PNGs (e.g., CSAT class distribution, ANN learning curves, final model comparison) can be placed under `assets/` or `images/` in a future update.

---

## Limitations, Roadmap and Author

### Limitations

- **Modest pre-survey signal on minority ratings:** Without post-survey `Customer Remarks`, tabular operational metadata alone has limited power separating rare middle ratings (scores 2 and 3) from dominant scores (1 and 5).
- **Order-metadata timing:** The CSV export does not independently prove system write times for `Item_price` and `order_date_time`; deployments where order lookups lag behind ticket closure should drop those conditional fields from `build_features()`.
- **Timestamp anomalies:** Negative `response_time_min` (3,128 rows) and negative `order_to_report_hr` (58 rows) indicate clock skew or export ordering issues and are flagged as invalid rather than silently overwritten.
- **Observational scope:** EDA and hypothesis test results reflect statistical associations only and do not establish causal drivers of customer satisfaction.

### Roadmap

- Add an automated `pytest` suite covering `build_features()`, schema drift, and reload parity.
- Build a lightweight Streamlit or FastAPI local demo backed strictly by `artifacts/deepcsat_ann/`.
- Explore ordinal regression / cumulative-link loss and probability calibration (temperature scaling) to improve minority-class reliability without sacrificing ordinal MAE.
- Add queue-level monitoring slices (channel x shift x tenure) and model retraining checks on newer monthly exports.

### Author

**Ujwal Vinod Bamb**  
MS in Computer Science: AI Systems & ML Engineering (Individual Capstone)  
GitHub: https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction.git

### Academic Disclaimer

This repository is an individual academic capstone project developed for educational and portfolio demonstration purposes. Performance metrics reflect offline evaluation on a historical Shopzilla support snapshot and should not be used for automated customer-facing or personnel decisions without domain validation, ongoing monitoring, and human review.
