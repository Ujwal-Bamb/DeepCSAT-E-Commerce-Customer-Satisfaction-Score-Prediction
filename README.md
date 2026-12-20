# DeepCSAT - E-Commerce Customer Satisfaction Score Prediction Using ANN

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepCSATNet-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-9%2F9%20passing-2ea44f)

Pre-survey Customer Satisfaction (CSAT 1-5) prediction for e-commerce support interactions using a leak-free PyTorch Artificial Neural Network (ANN), reproducible scikit-learn preprocessing, automated pytest verification, and a deployed Streamlit web application.

**Live Application:** [Open DeepCSAT on Streamlit Community Cloud](https://deepcsat-e-commerce-customer-satisfaction-score-prediction-vpk.streamlit.app/)  
**Project Demonstration:** [Watch the DeepCSAT Application Demo](https://drive.google.com/file/d/1bToa_G96kZWq6ikCuyDjFa2wvbNdochc/view?usp=sharing)  
**GitHub Repository:** [Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction](https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction.git)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Objectives and Business Use Case](#project-objectives-and-business-use-case)
- [Project Demonstration](#project-demonstration)
- [Application Screenshots](#application-screenshots)
- [Problem Statement](#problem-statement)
- [Prediction Scenario and Intended Users](#prediction-scenario-and-intended-users)
- [Dataset Overview and Data Privacy](#dataset-overview-and-data-privacy)
- [Leakage Prevention Strategy](#leakage-prevention-strategy)
- [EDA and Hypothesis Testing Summary](#eda-and-hypothesis-testing-summary)
- [Feature Engineering and Preprocessing](#feature-engineering-and-preprocessing)
- [ANN Architecture and Training Methodology](#ann-architecture-and-training-methodology)
- [Data Split Methodology](#data-split-methodology)
- [Model Evaluation Metrics and Honest Interpretation](#model-evaluation-metrics-and-honest-interpretation)
- [Application Architecture and Features](#application-architecture-and-features)
- [Repository Structure](#repository-structure)
- [Technology Stack](#technology-stack)
- [Local Setup, Running the App and Testing](#local-setup-running-the-app-and-testing)
- [Model Artifacts and Deployment](#model-artifacts-and-deployment)
- [Reproducibility and Version Compatibility](#reproducibility-and-version-compatibility)
- [Responsible Use, Limitations and Future Improvements](#responsible-use-limitations-and-future-improvements)
- [Author and Attribution](#author-and-attribution)

---

## Project Overview

DeepCSAT is an individual Master's in Data Science capstone project that estimates customer satisfaction scores (`CSAT Score`, integers 1 through 5) for Shopzilla e-commerce support interactions. Rather than relying on post-survey feedback that arrives late and only on a subset of tickets, the system models operational metadata available at interaction completion to support proactive triage.

The pipeline enforces strict temporal leakage boundaries, compares three model families (Logistic Regression, HistGradientBoostingClassifier, and a PyTorch ANN) on a stratified `70% / 15% / 15%` split, packages six lightweight deployment artifacts under `artifacts/deepcsat_ann/`, and serves predictions through a four-page Streamlit application.

---

## Project Objectives and Business Use Case

1. **Quantify operational support patterns:** Analyze 85,907 support tickets across channels, categories, agent shifts, tenure buckets, managers, and timestamps using 15 exploratory charts and 3 statistical hypothesis tests.
2. **Enforce strict pre-survey integrity:** Exclude all post-survey feedback, survey timestamps, derived text indicators, identifiers, and near-empty columns from modeling and inference.
3. **Train and compare reproducible models:** Evaluate class-weighted Logistic Regression, HistGradientBoostingClassifier, and PyTorch ANN (`DeepCSATNet`) models with both classification and ordinal MAE metrics on an untouched test split.
4. **Deliver a usable inference interface:** Deploy a CPU-based Streamlit web application supporting single-ticket scoring, batch CSV triage with zero-PII template export, and transparent model documentation.

---

## Project Demonstration

- **Live Deployed App:** [https://deepcsat-e-commerce-customer-satisfaction-score-prediction-vpk.streamlit.app/](https://deepcsat-e-commerce-customer-satisfaction-score-prediction-vpk.streamlit.app/)
- **Video Walkthrough:** [**Watch the DeepCSAT Application Demo**](https://drive.google.com/file/d/1bToa_G96kZWq6ikCuyDjFa2wvbNdochc/view?usp=sharing)

---

## Application Screenshots

The screenshots below illustrate all four pages of the DeepCSAT Streamlit application and a sample single-ticket inference result.

### 1. Dashboard and Verified Test Metrics
![DeepCSAT Dashboard](docs/images/DeepCSAT_01_Dashboard.png)  
*Overview page showing the pre-survey prediction scenario, CSAT rating scale definitions, leakage guardrails, verified held-out test metrics, and model snapshot.*

### 2. Single Ticket Prediction Form
![DeepCSAT Single Prediction Form](docs/images/DeepCSAT_02_Single_Prediction.png)  
*Structured input form mapped directly to the primary feature pipeline columns (`Issue_reported at`, `issue_responded`, optional `order_date_time` and `Item_price`, and operational routing metadata).*

### 3. Single Ticket Prediction Output and Class Probabilities
![DeepCSAT Single Prediction Result](docs/images/DeepCSAT_05_Single_Prediction_Result.png)  
*Prediction output displaying the risk-tier triage badge, predicted CSAT rating, probability-weighted expected rating, low-confidence note when top probability is below 30%, and interactive five-class probability chart.*

### 4. Batch Prediction and Distribution Summary
![DeepCSAT Batch Prediction](docs/images/DeepCSAT_03_Batch_Prediction.png)  
*Batch CSV workflow with synthetic zero-PII template download, column validation, automatic stripping of prohibited post-survey columns, class distribution chart, preview table, and downloadable predictions CSV.*

### 5. Model Information and Governance
![DeepCSAT Model Information](docs/images/DeepCSAT_04_Model_Information.png)  
*Architecture specification (`DeepCSATNet`), training configuration, stratified 70/15/15 split sizes, held-out test metrics, leakage-prevention methodology, and known limitations.*

---

## Problem Statement

Delayed, low-response post-ticket surveys hide dissatisfied e-commerce shoppers and slow down support escalations. Building a reliable pre-survey CSAT triage model requires cleaning noisy timestamps without silent distortion, preventing temporal data leakage from post-survey text and timestamps, accounting for severe class imbalance (score 5 represents 69.40% of tickets while scores 2 and 3 represent only 1.49% and 2.98%), and evaluating honestly across both minority-class and ordinal error metrics.

---

## Prediction Scenario and Intended Users

**Prediction point:** After a customer support interaction is completed, **before** the customer submits the post-interaction satisfaction survey.

**Intended users:** Support operations analysts, QA reviewers, and team leads who want a transparent, non-automated triage signal to prioritize potentially dissatisfied tickets for manual review.

---

## Dataset Overview and Data Privacy

- **Records and columns:** 85,907 support ticket rows and 20 columns (0 exact duplicate rows; 0 duplicate `Unique id` values).
- **Target variable:** `CSAT Score` (integer rating from 1 to 5).
- **Class distribution:**
  - Score 1: 11,230 (13.07%)
  - Score 2: 1,283 (1.49%)
  - Score 3: 2,558 (2.98%)
  - Score 4: 11,219 (13.06%)
  - Score 5: 59,617 (69.40%)
- **Missingness highlights:** `connected_handling_time` (99.72%), `Customer_City` (80.12%), `Product_category` (79.98%), `Item_price` (79.97%), `order_date_time` (79.96%), `Customer Remarks` (66.54%), `Order_id` (21.22%).
- **Data privacy:** Raw customer datasets (`*.csv`, `data/raw/*.csv`), credentials, `.env` files, virtual environments (`.venv/`), and Python caches are excluded via `.gitignore`. The Streamlit app never requires the training dataset and strips prohibited columns from uploaded batch CSVs.

---

## Leakage Prevention Strategy

| Field / Column | Primary Model Status | Rationale |
|---|---|---|
| `Customer Remarks` | Excluded (retrospective EDA only) | Written feedback arrives with the survey response; analyzed only in Chart 4, Chart 9, and Hypothesis 3. |
| `Survey_response_Date` | Excluded | Post-interaction survey submission timestamp. |
| `survey_lag_hr` | Excluded | Derived directly from `Survey_response_Date`. |
| `has_remarks` | Excluded | Derived directly from `Customer Remarks`. |
| `Unique id`, `Order_id` | Excluded | Identifiers that risk memorization with zero generalization. |
| `connected_handling_time` | Excluded | Missing in 99.72% of records (85,665 / 85,907). |
| `Item_price` | Conditional retention | Retained with `has_item_price` missingness flag and train-only median imputation. |
| `Issue_reported at`, `issue_responded`, `order_date_time` | Validated durations + flags | Negative deltas are converted to `NaN` (not silently clipped) and flagged explicitly. |
| `channel_name`, `category`, `Sub-category`, `Product_category`, `Tenure Bucket`, `Agent Shift`, `Manager` | Retained | Operational support routing metadata; missing values mapped to `"Unknown"`. |

*Note:* The CSV export alone does not independently prove exact database write timestamps for every field (notably `Item_price` and `order_date_time`).

---

## EDA and Hypothesis Testing Summary

- **Channel patterns:** Inbound handles 68,142 tickets (mean CSAT 4.2514), Outcall 14,742 (4.2699), and Email 3,023 (3.8991).
- **Shift and tenure variation:** Morning shifts record the lowest mean CSAT (4.1895) while Split shifts lead (4.4274); On Job Training averages 4.1452 vs 4.3465 for 61-90 days tenure.
- **Timestamp quality:** `response_time_min` has 3,128 negative values, 2,448 zero values, and ranges from -1,437 to 5,758 minutes. `order_date_time` has 68,693 missing values (79.96%).
- **Hypothesis tests (`alpha = 0.05`; statistical association does not prove causation):**
  - **H1 (Spearman rank correlation, `Item_price` vs `CSAT Score`):** `n = 17,206`, `rho = -0.0927`, `p = 3.5689e-34` (Reject H0; very weak monotonic association).
  - **H2 (Right-tailed proportion z-test, `CSAT >= 4` > 50%):** `70,836 / 85,907` (`82.46%`), `z = 250.1197`, `p = 0.0000e+00` (Reject H0).
  - **H3 (Mann-Whitney U, retrospective post-hoc EDA only):** With remarks `n = 28,742` (mean `4.0732`) vs without remarks `n = 57,165` (mean `4.3271`), `U = 788,843,810.0`, `p = 1.0618e-31` (Reject H0). Not used in primary modeling or inference.

---

## Feature Engineering and Preprocessing

Both training and inference share one reusable feature builder: [`artifacts/deepcsat_ann/features.py`](artifacts/deepcsat_ann/features.py) (`build_features(raw_input)`).

- **13 numeric features:** `response_time_min_valid`, `response_time_missing_or_invalid`, `response_time_neg_flag`, `response_time_zero_flag`, `log_response_time_valid`, `order_to_report_hr_valid`, `order_date_missing_flag`, `order_to_report_neg_flag`, `report_hour`, `report_dow`, `item_price_raw`, `has_item_price`, `log_item_price`.
- **7 categorical features:** `channel_name`, `category`, `Sub-category`, `Product_category`, `Tenure Bucket`, `Agent Shift`, `Manager`.
- **Preprocessing (`preprocessor.joblib`):** `ColumnTransformer` combining median imputation + `StandardScaler` on numeric features and constant `"Unknown"` imputation + `OneHotEncoder(handle_unknown="ignore")` on categorical features, producing **110 encoded input features**. Fitted strictly on the 70% training split.

---

## ANN Architecture and Training Methodology

The deployed capstone model is `DeepCSATNet` (`DeepCSAT ANN (Weighted)`):

```text
Input (110)
  -> Linear(110 -> 256) -> BatchNorm1d -> SiLU -> Dropout(0.35)
  -> Linear(256 -> 128) -> BatchNorm1d -> SiLU -> Dropout(0.25)
  -> Linear(128 -> 5)   -> Softmax probabilities (CSAT 1 to 5)
```

- **Loss function:** `nn.CrossEntropyLoss(weight=class_weights)` using balanced weights computed strictly from training labels (`0..4` -> CSAT `1..5`).
- **Optimizer and scheduler:** `AdamW` (`lr=0.001`, `weight_decay=0.001`) with `ReduceLROnPlateau` monitoring validation Macro F1.
- **Regularization and stopping:** Early stopping on validation Macro F1 (`patience=6`, `max_epochs=25`, `batch_size=256`, `seed=42`) with best-checkpoint restoration and `BatchNorm1d` trailing-batch safety.
- **Safe loading:** `app/predictor.py` loads `model.pt` on CPU with `weights_only=True` (with a `TypeError` fallback message for older PyTorch versions).

---

## Data Split Methodology

| Split | Rows | Share | Purpose |
|---|---:|---:|---|
| Train | 60,134 | 70.00% | Fit imputer, scaler, encoder, class weights, and model parameters |
| Validation | 12,886 | 15.00% | Hyperparameter tuning, model selection, LR scheduling, and early stopping |
| Test | 12,887 | 15.00% | Untouched final evaluation only |
| **Total** | **85,907** | **100.00%** | Stratified on `CSAT Score` (`random_state=42`) |

---

## Model Evaluation Metrics and Honest Interpretation

### Deployed Model Held-Out Test Metrics (`DeepCSAT ANN (Weighted)`)

| Metric | Value |
|---|---:|
| Accuracy | 0.432762 |
| Balanced Accuracy | 0.274445 |
| Macro F1 | 0.236186 |
| Weighted F1 | 0.490494 |
| Hard Ordinal MAE | 1.333670 |
| Expected-rating MAE | 1.615651 |

### Cross-Model Comparison (Untouched 15% Test Split)

| Model | Accuracy | Balanced Acc | Macro F1 | Weighted F1 | Hard Ordinal MAE (1-5) | Expected Ordinal MAE (1-5) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Tuned, C=3.0) | 0.3976 | 0.2789 | 0.2271 | 0.4674 | 1.3758 | 1.6410 |
| HistGradientBoosting (Tuned) | 0.6968 | 0.2131 | 0.1904 | 0.5864 | 0.7481 | 0.9753 |
| DeepCSAT ANN (Unweighted) | 0.6934 | 0.2215 | 0.2042 | 0.5942 | 0.7655 | 1.0094 |
| **DeepCSAT ANN (Weighted, Deployed)** | **0.4328** | **0.2744** | **0.2362** | **0.4905** | **1.3337** | **1.6157** |

**Honest interpretation:** Score 5 dominates 69.40% of tickets while scores 2 (1.49%) and 3 (2.98%) are rare. Unweighted models achieve higher raw accuracy and lower ordinal MAE largely by predicting score 5. The class-weighted ANN improves Macro F1 (`0.236186`) and minority-class recall at the expense of lower raw accuracy (`0.432762`) and higher hard-label ordinal MAE (`1.333670`). Pre-survey operational metadata alone does not yield high classification accuracy; predictions are noisy triage estimates, not guaranteed customer ratings.

*Metric definitions:* Hard-label Ordinal MAE is `mean_absolute_error(y_true_1_to_5, y_pred_0_to_4 + 1)`. Expected-rating MAE is `mean_absolute_error(y_true_1_to_5, sum(k * p_k for k in 1..5))`.

---

## Application Architecture and Features

```mermaid
flowchart LR
    A["Raw Ticket Input<br/>(Single Form or CSV)"] --> B["Input Validation<br/>Strip Prohibited Columns"]
    B --> C["build_features()<br/>artifacts/deepcsat_ann/features.py"]
    C --> D["preprocessor.joblib<br/>Impute / Scale / OneHot (110)"]
    D --> E["DeepCSATNet (model.pt)<br/>PyTorch CPU Inference"]
    E --> F["Predicted CSAT (1-5)<br/>+ 5 Class Probabilities<br/>+ Risk Tier Badge"]
```

- **Dashboard:** Project overview, CSAT rating scale definitions, verified held-out test metrics, class imbalance disclaimer, and model snapshot.
- **Single Prediction:** Validated form with safe dropdown defaults (`_safe_index()`), negative-duration warnings, risk-tier pill badge (`High Risk`, `Monitor`, `Low Risk`), expected rating vs predicted score summary, low-confidence alert when top probability `< 0.30`, and interactive Altair probability chart.
- **Batch Prediction:** CSV upload with required/optional column validation, empty-DataFrame guards, prohibited column stripping with `validation_warnings`, zero-PII downloadable sample CSV template, predicted class distribution chart, preview table, and downloadable `deepcsat_predictions.csv`.
- **Model Information:** Architecture summary, training hyperparameters, 70/15/15 split sizes, held-out test metrics, leakage-prevention methodology, and known limitations.

---

## Repository Structure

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
|-- docs/
|   `-- images/
|       |-- DeepCSAT_01_Dashboard.png
|       |-- DeepCSAT_02_Single_Prediction.png
|       |-- DeepCSAT_03_Batch_Prediction.png
|       |-- DeepCSAT_04_Model_Information.png
|       `-- DeepCSAT_05_Single_Prediction_Result.png
|-- notebooks/
|   `-- DeepCSAT_Ecommerce_CSAT_Prediction_ANN.ipynb
`-- tests/
    `-- test_predictor.py
```

---

## Technology Stack

- **Modeling & ML:** PyTorch (`DeepCSATNet`), scikit-learn (`1.7.1`), joblib, SciPy, statsmodels
- **Data & Visualization:** pandas, NumPy, Altair, Matplotlib, seaborn
- **Application & Deployment:** Streamlit Community Cloud (CPU inference)
- **Quality & Testing:** pytest (`9` automated unit tests)

---

## Local Setup, Running the App and Testing

```bash
git clone https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction.git
cd DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction

python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

**Run the Streamlit application:**

```bash
streamlit run app/main.py
```

**Run automated tests:**

```bash
pytest -v tests/test_predictor.py
```

Tests verify artifact loading, single and batch prediction schemas, missing values and negative timestamps, unseen categorical values, invalid input errors, prohibited column stripping, probability normalization, valid `1-5` outputs, and standalone reload parity against the raw saved model.

---

## Model Artifacts and Deployment

### Six Saved Artifacts (`artifacts/deepcsat_ann/`)

| File | Description |
|---|---|
| [`model.pt`](artifacts/deepcsat_ann/model.pt) | Trained PyTorch `DeepCSATNet` state dict. |
| [`config.json`](artifacts/deepcsat_ann/config.json) | Architecture, training hyperparameters, class weights, split sizes, and test metrics. |
| [`preprocessor.joblib`](artifacts/deepcsat_ann/preprocessor.joblib) | Fitted scikit-learn `ColumnTransformer` (fit on training split only). |
| [`feature_schema.json`](artifacts/deepcsat_ann/feature_schema.json) | Ordered numeric/categorical feature schema and excluded leakage fields. |
| [`features.py`](artifacts/deepcsat_ann/features.py) | Reusable `build_features(raw_input)` function shared by training and inference. |
| [`README.md`](artifacts/deepcsat_ann/README.md) | Artifact usage guide, inference flow, and limitations. |

### Streamlit Community Cloud Deployment

- **Main file path:** `app/main.py`
- **Branch:** `main`
- **Python version:** Select **`3.13`** in **Settings -> Advanced settings -> Python version** (Streamlit Community Cloud ignores `runtime.txt` and `.python-version`).
- **CPU PyTorch & exact scikit-learn:** `requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cpu` and pins `scikit-learn==1.7.1`.

---

## Reproducibility and Version Compatibility

- **Training / artifact environment:** Python `3.13.8`, scikit-learn `1.7.1`, PyTorch `2.10.0.dev20251206+cpu`, NumPy `2.3.1`, pandas `2.3.1`, joblib `1.5.1`.
- **Why `scikit-learn==1.7.1` is pinned:** Deploying on newer scikit-learn versions (such as `1.10.0` under Python `3.14`) raises a `SimpleImputer` `_fill_dtype` compatibility error when unpickling `preprocessor.joblib`.
- **Path portability:** `app/predictor.py` resolves `artifacts/deepcsat_ann/` relative to `__file__`, ensuring consistent execution regardless of working directory.
- **Canonical notebook:** [`notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN.ipynb`](notebooks/DeepCSAT_Ecommerce_CSAT_Prediction_ANN.ipynb).

---

## Responsible Use, Limitations and Future Improvements

### Responsible Use and Limitations
- **Not production-proven for automated decisions:** Pre-survey predictions have modest Macro F1 (`0.236186`) and must not be used for automated customer-facing actions or employee evaluations without human review.
- **Class imbalance effects:** Rare middle ratings (scores 2 and 3) remain difficult to distinguish from operational metadata alone.
- **Timestamp assumptions:** The source CSV does not independently prove exact system write times for order-metadata fields (`Item_price`, `order_date_time`).
- **Non-causal analysis:** EDA findings and hypothesis tests report statistical associations, not causation.

### Future Improvements
- Evaluate ordinal cumulative-link loss functions and temperature-scaling probability calibration.
- Add automated GitHub Actions CI to run `pytest` on every pull request and push.
- Monitor prediction distributions and queue-level drift across newer monthly support exports.
- Collect verified pre-survey operational signals (for example, live queue wait time or transfer count) to improve minority-class recall legitimately.

---

## Author and Attribution

**Ujwal Vinod Bamb**  
MS in Computer Science: AI Systems & ML Engineering (Individual Capstone)  
GitHub: [https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction.git](https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction.git)

*Academic capstone project developed for educational and portfolio demonstration purposes.*
