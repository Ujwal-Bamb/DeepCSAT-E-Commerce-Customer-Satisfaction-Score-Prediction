# DeepCSAT - E-Commerce Customer Satisfaction Prediction Using ANN

An end-to-end Machine Learning project that predicts e-commerce customer satisfaction (CSAT) scores using an Artificial Neural Network (ANN).

The project includes data analysis, statistical hypothesis testing, feature engineering, model development, evaluation and an interactive Streamlit application.

## Project Overview

DeepCSAT aims to predict customer satisfaction scores on a scale of 1 to 5 based on eligible customer support interaction information.

The primary prediction scenario is:

> Predict the customer's likely CSAT score after the support interaction is completed but before the customer submits the satisfaction survey.

The project compares three machine learning approaches:

- Logistic Regression
- HistGradientBoosting
- Artificial Neural Network (ANN)

The ANN is the central model of this capstone project.

## Objectives

- Explore and understand e-commerce customer support data.
- Identify patterns associated with customer satisfaction.
- Perform statistical hypothesis testing.
- Prepare and preprocess features for machine learning.
- Develop and compare multiple classification models.
- Evaluate model performance, including minority-class performance.
- Build a reusable prediction pipeline.
- Develop an interactive Streamlit application.

## Dataset

**Dataset:** `eCommerce_Customer_support_data.csv`

The dataset contains customer support interaction records and the corresponding CSAT ratings.

Expected dataset size from the initial inspection:

- Records: approximately 85,907
- Columns: 20
- Target variable: `CSAT Score`
- Target classes: 1, 2, 3, 4 and 5

The dataset is used locally for development. Do not upload the original customer dataset or personally identifiable customer information to the public GitHub repository.

## Project Architecture

```text
DeepCSAT/
|
|-- notebooks/
|   |-- DeepCSAT_Ecommerce_CSAT_Prediction_ANN_FINAL.ipynb
|
|-- artifacts/
|   |-- deepcsat_ann/
|       |-- model.pt
|       |-- config.json
|       |-- preprocessor.joblib
|       |-- feature_schema.json
|       |-- features.py
|       |-- README.md
|
|-- app/
|   |-- streamlit_app.py
|   |-- components/
|   |-- utils/
|
|-- tests/
|   |-- test_features.py
|   |-- test_prediction.py
|
|-- requirements.txt
|-- README.md
|-- .gitignore
```

The final structure may be simplified according to the implemented application.

## Machine Learning Workflow

1. Data loading and inspection.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. Statistical hypothesis testing.
5. Feature engineering.
6. Stratified train, validation and test splitting.
7. Model development.
8. Hyperparameter tuning using validation data.
9. Model evaluation using the untouched test set.
10. Model interpretation.
11. Model artifact creation.
12. Prediction pipeline validation.

### Data Leakage Prevention

The prediction pipeline excludes fields that are unavailable or inappropriate for the defined prediction scenario, including:

- `Customer Remarks`
- `Survey_response_Date`
- `survey_lag_hr`
- `has_remarks`
- `Unique id`
- `Order_id`

Customer Remarks may be used in retrospective descriptive analysis, including Hypothesis 3, but are not used as primary prediction features.

`connected_handling_time` is excluded from primary features due to its very high missingness. `Item_price` is retained only if its pre-survey availability can be documented; otherwise, it is excluded.

## Models

### 1. Logistic Regression

Used as the baseline classification model.

### 2. HistGradientBoosting

Used to evaluate a tree-based boosting approach.

### 3. Artificial Neural Network

The main deep learning model, implemented using PyTorch.

The ANN architecture uses:

- Fully connected hidden layers
- Batch Normalization
- SiLU activation
- Dropout regularization
- AdamW optimizer
- Validation-based early stopping
- Learning-rate scheduling
- Optional class-weighted loss

Weighted and unweighted ANN configurations are compared during model evaluation.

## Evaluation Metrics

Models are evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- Balanced Accuracy
- Per-class Precision, Recall and F1-score
- Confusion Matrix
- Ordinal Mean Absolute Error (MAE)

Ordinal MAE measures the average absolute difference between the actual and predicted CSAT ratings on the original 1-5 scale.

## Streamlit Application

The project uses Streamlit for the interactive application.

Planned application sections:

- **Dashboard:** Project overview and model information.
- **CSAT Prediction:** Enter customer support information and obtain a predicted CSAT rating.
- **Model Insights:** Explore evaluation metrics and model performance.
- **About:** Project methodology, technologies and limitations.

### Prediction Workflow

```text
User Input
    |
    v
Feature Construction
    |
    v
Fitted Preprocessing Pipeline
    |
    v
Trained ANN Model
    |
    v
Predicted CSAT Rating
    |
    v
Five-Class Probability Distribution
```

The Streamlit application must use the same feature construction and preprocessing logic as the training pipeline.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Application | Streamlit |
| Development | VS Code, Jupyter Notebook, Google Colab |
| Version Control | Git, GitHub |

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/DeepCSAT.git
cd DeepCSAT
```

Replace `YOUR_USERNAME` with the actual GitHub username.

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the model artifacts

Ensure the trained model and required preprocessing artifacts are available under:

```text
artifacts/deepcsat_ann/
```

The application requires the trained ANN, preprocessing pipeline, configuration and feature construction logic.

### 5. Run the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal.

## Reproducibility

The notebook uses controlled random seeds for Python, NumPy and PyTorch where supported.

The final training configuration, feature schema and fitted preprocessing pipeline should be retained with the model artifacts.

The train, validation and test datasets are separated using stratified splitting. The test set is reserved for final evaluation and is not used for hyperparameter tuning or early stopping.

## Model Artifacts

The deployment artifact directory contains:

| File | Purpose |
|---|---|
| `model.pt` | Trained ANN weights |
| `config.json` | Model architecture and training configuration |
| `preprocessor.joblib` | Fitted preprocessing pipeline |
| `feature_schema.json` | Input feature definitions and ordering |
| `features.py` | Reusable feature construction logic |
| `README.md` | Artifact usage and documentation |

## Project Status

The project is being developed in the following stages:

- [ ] Finalize and validate the ML notebook.
- [ ] Complete model evaluation and model comparison.
- [ ] Save and verify deployment artifacts.
- [ ] Set up the VS Code development environment.
- [ ] Integrate the ANN prediction pipeline.
- [ ] Complete the Streamlit interface.
- [ ] Test prediction and preprocessing consistency.
- [ ] Complete GitHub documentation.
- [ ] Deploy the Streamlit application.

## Limitations

- CSAT ratings are imbalanced across the five classes.
- Minority-class predictions may be less reliable.
- Predictions represent estimated customer satisfaction, not guaranteed customer feedback.
- Model performance depends on the availability and quality of input features.
- Retrospective fields must not be used in the primary pre-survey prediction pipeline.
- Model performance and deployment readiness must be established through actual validation and testing.

## Author

**Individual Master's in Data Science Capstone Project**

Project: DeepCSAT - E-Commerce Customer Satisfaction Prediction Using ANN

## Disclaimer

This project is developed for academic and educational purposes. Predictions are estimates based on historical customer support data and should not be interpreted as guaranteed customer satisfaction outcomes.
