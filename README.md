# DeepCSAT - E-Commerce Customer Satisfaction Score Prediction Using ANN

Predicting pre-survey customer satisfaction scores (CSAT 1 to 5) for e-commerce support interactions using a leak-free, reproducible PyTorch Artificial Neural Network (ANN) and an interactive Streamlit web application.

**Metadata:** `Domain: E-Commerce Customer Support (Multiclass Classification)` | `Framework: PyTorch + scikit-learn + Streamlit` | `Split: Stratified 70/15/15 (Train/Val/Test)` | `Tests: 9/9 pytest passing`

GitHub Repository: https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction

---

## Quick Navigation

- [Business Problem and Objectives](#business-problem-and-objectives)
- [Dataset Description and Privacy Note](#dataset-description-and-privacy-note)
- [Prediction Scope and Leakage Prevention](#prediction-scope-and-leakage-prevention)
- [EDA and Hypothesis Testing Overview](#eda-and-hypothesis-testing-overview)
- [ANN Architecture and Evaluation Results](#ann-architecture-and-evaluation-results)
- [Streamlit Application Features](#streamlit-application-features)
- [Project Directory Structure](#project-directory-structure)
- [Installation and Local Execution](#installation-and-local-execution)
- [Automated Testing](#automated-testing)
- [Streamlit Community Cloud Deployment](#streamlit-community-cloud-deployment)
- [Limitations, Future Improvements and Author](#limitations-future-improvements-and-author)

---

## Business Problem and Objectives

Delayed, low-response post-ticket surveys hide dissatisfied e-commerce shoppers and slow down support escalations. DeepCSAT provides a pre-survey estimation workflow to help support teams flag potentially dissatisfied tickets early.

**Project objectives:**
1. Analyze operational support patterns across 85,907 Shopzilla tickets using 15 exploratory charts and 3 statistical hypothesis tests.
2. Build a leak-free preprocessing and modeling pipeline strictly scoped to features available before survey submission.
3. Compare three model families (Logistic Regression, HistGradientBoostingClassifier, and PyTorch ANN) on a stratified 70/15/15 train/validation/test split.
4. Package the trained ANN into six lightweight deployment artifacts and serve them via a tested, reproducible Streamlit application.

---

## Dataset Description and Privacy Note

- **Size:** 85,907 records and 20 columns (0 exact duplicate rows, 0 duplicate `Unique id` values).
- **Target:** `CSAT Score` (integer ratings 1 to 5).
- **Class imbalance:** Score 5 dominates with 59,617 tickets (69.40%); score 1 has 11,230 (13.07%), score 4 has 11,219 (13.06%), score 3 has 2,558 (2.98%), and score 2 has 1,283 (1.49%).
- **Missingness highlights:** `connected_handling_time` (99.72%), `Customer_City` (80.12%), `Product_category` (79.98%), `Item_price` (79.97%), `order_date_time` (79.96%), `Customer Remarks` (66.54%), `Order_id` (21.22%).
- **Privacy note:** Do not commit raw PII, credentials, `.env` files, or large raw CSV datasets to Git. `.gitignore` excludes `*.csv` and `data/raw/*.csv`.

---

## Prediction Scope and Leakage Prevention

**Primary prediction scenario:** Predict the customer's likely CSAT score (1 to 5) **after** the support interaction completes, **before** the customer submits the satisfaction survey.

| Feature / Field Group | Handling in Primary Pipeline | Rationale |
|---|---|---|
| `Customer Remarks` | **Excluded** (post-hoc EDA only) | Written feedback arrives with the survey response; used only in retrospective EDA (e.g., Hypothesis 3). |
| `Survey_response_Date`, `survey_lag_hr` | **Excluded** | Post-interaction survey submission timestamp and derived lag (temporal leakage). |
| `has_remarks` | **Excluded** | Derived from `Customer Remarks` (temporal leakage). |
| `Unique id`, `Order_id` | **Excluded** | Row and order identifiers cause memorization and zero generalization. |
| `connected_handling_time` | **Excluded** | Missing in approximately 99.72% of records. |
| `Item_price` | **Conditional retention** | Paired with `has_item_price` flag and training-only median imputation. |
| `Issue_reported at`, `issue_responded`, `order_date_time` | **Validated deltas + flags** | Negative `response_time_min` (3,128 rows) and negative `order_to_report_hr` (58 rows) are set to `NaN` with explicit binary anomaly flags rather than silently clipped. |
| `channel_name`, `category`, `Sub-category`, `Product_category`, `Tenure Bucket`, `Agent Shift`, `Manager` | **Retained** | Operational routing metadata; missing values mapped to `"Unknown"`. |

---

## EDA and Hypothesis Testing Overview

- **Channel patterns:** Inbound handles 68,142 tickets (mean CSAT 4.2514), Outcall 14,742 (4.2699), Email 3,023 (3.8991).
- **Shift and tenure:** Morning shifts post the lowest mean CSAT (4.1895) while Split shifts lead (4.4274); On Job Training averages 4.1452 vs 4.3465 for 61-90 days tenure.
- **Hypothesis tests (alpha = 0.05; associations are non-causal):**
  - **H1 (Spearman, `Item_price` vs `CSAT Score`):** n = 17,206, rho = -0.0927, p = 3.5689e-34 (Reject H0; very weak monotonic link).
  - **H2 (Right-tailed proportion z-test, `CSAT >= 4` > 50%):** 70,836 / 85,907 (82.46%), z = 250.1197, p below floating-point precision (Reject H0).
  - **H3 (Mann-Whitney U, retrospective post-hoc EDA only):** With remarks n = 28,742 (mean 4.0732) vs no remarks n = 57,165 (mean 4.3271), U = 788,843,810.0, p = 1.0618e-31 (Reject H0). Not used in primary modeling or inference.

---

## ANN Architecture and Evaluation Results

**Deployed model:** `DeepCSATNet` (`DeepCSAT ANN (Weighted)`) saved under `artifacts/deepcsat_ann/`.

- **Architecture:** `110 encoded features -> Linear(256) -> BatchNorm1d -> SiLU -> Dropout(0.35) -> Linear(128) -> BatchNorm1d -> SiLU -> Dropout(0.25) -> Linear(5)`
- **Training setup:** `AdamW` (`lr=0.001`, `weight_decay=0.001`), `ReduceLROnPlateau` scheduler, train-only balanced class weights via `nn.CrossEntropyLoss(weight=class_weights)`, early stopping on validation Macro F1 (`patience=6`, `max_epochs=25`, `batch_size=256`, `seed=42`).
- **Stratified split:** Train `60,134` (70.00%) | Validation `12,886` (15.00%) | Test `12,887` (15.00%).

### Final Held-Out Test Metrics (Untouched 15% Test Split)

| Model | Accuracy | Balanced Acc | Macro F1 | Weighted F1 | Hard Ordinal MAE (1-5) | Expected Ordinal MAE (1-5) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Tuned, C=3.0) | 0.3976 | 0.2789 | 0.2271 | 0.4674 | 1.3758 | 1.6410 |
| HistGradientBoosting (Tuned) | 0.6968 | 0.2131 | 0.1904 | 0.5864 | 0.7481 | 0.9753 |
| DeepCSAT ANN (Unweighted) | 0.6934 | 0.2215 | 0.2042 | 0.5942 | 0.7655 | 1.0094 |
| **DeepCSAT ANN (Weighted, Deployed)** | **0.432762** | **0.274445** | **0.236186** | **0.490494** | **1.33367** | **1.615651** |

*Honest interpretation:* Pre-survey operational metadata alone has modest predictive power, especially on rare middle ratings (scores 2 and 3). The class-weighted ANN improves Macro F1 (0.236186) and minority-class recall at the expense of lower raw accuracy (0.432762) and higher hard-label ordinal MAE (1.33367).

---

## Streamlit Application Features

Entry point: [app/main.py](app/main.py) (powered by [app/predictor.py](app/predictor.py) on CPU by default).

- **Dashboard:** Project overview, CSAT rating scale definitions, verified test metrics, class imbalance disclaimer, and model snapshot.
- **Single Prediction:** Validated ticket-interaction form mapped directly to raw pipeline columns (`Issue_reported at`, `issue_responded`, optional `order_date_time`, optional `Item_price`, `channel_name`, `category`, `Sub-category`, `Product_category`, `Tenure Bucket`, `Agent Shift`, `Manager`), predicted CSAT rating, Altair probability bar chart, and disclaimer.
- **Batch Prediction:** CSV upload with required/optional column validation, automatic removal/warning for prohibited post-survey columns, prediction summary metrics, class distribution chart, preview table, and downloadable `deepcsat_predictions.csv`.
- **Model Information:** Full ANN architecture, training configuration, 70/15/15 split sizes, held-out test metrics, leakage-prevention methodology, and limitations.

---

## Project Directory Structure

```text
.
|-- .gitignore
|-- README.md
|-- requirements.txt
|-- app/
|   |-- __init__.py
|   |-- main.py
|   `-- predictor.py
|-- artifacts/
|   `-- deepcsat_ann/
|       |-- README.md
|       |-- config.json
|       |-- feature_schema.json
|       |-- features.py
|       |-- model.pt
|       `-- preprocessor.joblib
|-- notebooks/
|   |-- DeepCSAT_Ecommerce_CSAT_Prediction_ANN.ipynb
|   `-- DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.ipynb
`-- tests/
    `-- test_predictor.py
```

---

## Installation and Local Execution

```bash
git clone https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction.git
cd DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction

python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app/main.py
```

`app/predictor.py` resolves `artifacts/deepcsat_ann/` relative to its own file path, so commands work regardless of the current working directory.

---

## Automated Testing

Run the pytest suite covering artifact loading, single/batch prediction, missing/negative timestamps, unseen categories, invalid inputs, prohibited column exclusion, output dimensions, probability normalization, and standalone reload parity:

```bash
pytest -v tests/test_predictor.py
```

Verified result: **9 passed in 9.20s**.

---

## Streamlit Community Cloud Deployment

1. Push this repository to GitHub (`main` branch).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click **New app** and select:
   - **Repository:** `Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction`
   - **Branch:** `main`
   - **Main file path:** `app/main.py`
4. Open **Advanced settings** and set **Python version** to **`3.13`** (required so `scikit-learn==1.7.1` matches the saved `preprocessor.joblib` artifact). Note: Streamlit Community Cloud ignores `runtime.txt` and `.python-version`, so Python 3.13 must be selected in the dashboard UI. If the app is already deployed, open **Settings -> Advanced settings**, switch Python to **3.13**, save, and reboot the app.
5. Streamlit Community Cloud installs dependencies automatically from `requirements.txt` (including `scikit-learn==1.7.1` and CPU-compatible PyTorch via `--extra-index-url https://download.pytorch.org/whl/cpu`) and loads the committed model artifacts under `artifacts/deepcsat_ann/` with no private data or secrets required.
6. After publishing, verify all four navigation pages (Dashboard, Single Prediction, Batch Prediction, Model Information) on the live URL.

---

## Limitations, Future Improvements and Author

### Limitations
- **Class imbalance & modest Macro F1:** Test Macro F1 is 0.236186. Predictions are noisy triage estimates and must not drive automated customer-facing or personnel decisions without human review.
- **Order-metadata timing:** The source CSV does not independently prove database write timestamps for `Item_price` and `order_date_time`.
- **Observational scope:** EDA and hypothesis tests report associations, not causation.

### Future Improvements
- Probability calibration (e.g., temperature scaling) and ordinal cumulative-link loss formulations.
- Queue-level drift monitoring across monthly exports.
- Optional CI workflow (GitHub Actions) running `pytest` on every push.

### Author
**Ujwal Vinod Bamb**  
MS in Computer Science: AI Systems & ML Engineering (Individual Capstone)  
Notebook reference: [notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.ipynb](notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.ipynb)  
GitHub: https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction
