"""Reusable primary feature builder for DeepCSAT (pre-survey prediction scenario).

Prediction scenario:
    Predict the customer's likely CSAT score (1 to 5) after the support interaction
    is completed, but BEFORE the customer submits the satisfaction survey.

Strictly excluded fields (leakage / identifier / near-empty):
    - Customer Remarks (post-hoc text; only collected with survey response)
    - Survey_response_Date (post-interaction survey submission timestamp)
    - survey_lag_hr (derived from Survey_response_Date)
    - has_remarks (derived from Customer Remarks)
    - Unique id (row identifier)
    - Order_id (high-cardinality order identifier)
    - connected_handling_time (99.72% missing)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Primary numeric columns produced by build_features()
NUMERIC_FEATURES: list[str] = [
    "response_time_min_valid",
    "response_time_missing_or_invalid",
    "response_time_neg_flag",
    "response_time_zero_flag",
    "log_response_time_valid",
    "order_to_report_hr_valid",
    "order_date_missing_flag",
    "order_to_report_neg_flag",
    "report_hour",
    "report_dow",
    "item_price_raw",
    "has_item_price",
    "log_item_price",
]

# Primary categorical columns produced by build_features()
CATEGORICAL_FEATURES: list[str] = [
    "channel_name",
    "category",
    "Sub-category",
    "Product_category",
    "Tenure Bucket",
    "Agent Shift",
    "Manager",
]

PROHIBITED_COLUMNS: tuple[str, ...] = (
    "Customer Remarks",
    "Survey_response_Date",
    "survey_lag_hr",
    "has_remarks",
    "Unique id",
    "Order_id",
    "connected_handling_time",
    "CSAT Score",
)

ALL_PRIMARY_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(raw_input: pd.DataFrame | dict) -> pd.DataFrame:
    """Build leak-free primary features for CSAT prediction.

    Args:
        raw_input: DataFrame or dict representing one or more support tickets.
            Prohibited post-survey columns and identifiers are ignored even if
            present in raw_input.

    Returns:
        DataFrame with exactly ALL_PRIMARY_FEATURES columns in deterministic order.
        No imputation of missing numeric statistics is performed here; that is
        delegated to the fitted sklearn preprocessor (training data only).
    """
    if isinstance(raw_input, dict):
        df = pd.DataFrame([raw_input])
    elif isinstance(raw_input, pd.DataFrame):
        df = raw_input.copy()
    else:
        raise TypeError("raw_input must be a pandas DataFrame or dict.")

    out = pd.DataFrame(index=df.index)

    # Parse operational timestamps (dayfirst=True matches Shopzilla export format)
    rep_series = df["Issue_reported at"] if "Issue_reported at" in df.columns else pd.Series(np.nan, index=df.index)
    res_series = df["issue_responded"] if "issue_responded" in df.columns else pd.Series(np.nan, index=df.index)
    ord_series = df["order_date_time"] if "order_date_time" in df.columns else pd.Series(np.nan, index=df.index)

    rep_dt = pd.to_datetime(rep_series, errors="coerce", dayfirst=True)
    res_dt = pd.to_datetime(res_series, errors="coerce", dayfirst=True)
    ord_dt = pd.to_datetime(ord_series, errors="coerce", dayfirst=True)

    # Response time validation: negative deltas reflect out-of-order timestamps
    rt_min = (res_dt - rep_dt).dt.total_seconds() / 60.0
    rt_neg = (rt_min < 0).fillna(False).astype(int)
    rt_zero = (rt_min == 0).fillna(False).astype(int)
    rt_valid = rt_min.where(rt_min >= 0, np.nan)
    rt_missing_or_invalid = rt_valid.isna().astype(int)

    out["response_time_min_valid"] = rt_valid.astype(float)
    out["response_time_missing_or_invalid"] = rt_missing_or_invalid.astype(int)
    out["response_time_neg_flag"] = rt_neg.astype(int)
    out["response_time_zero_flag"] = rt_zero.astype(int)
    out["log_response_time_valid"] = np.log1p(rt_valid).astype(float)

    # Order-to-report lag validation (negative deltas set to NaN + flagged)
    o2r_hr = (rep_dt - ord_dt).dt.total_seconds() / 3600.0
    ord_missing = ord_dt.isna().astype(int)
    o2r_neg = (o2r_hr < 0).fillna(False).astype(int)
    o2r_valid = o2r_hr.where(o2r_hr >= 0, np.nan)

    out["order_to_report_hr_valid"] = o2r_valid.astype(float)
    out["order_date_missing_flag"] = ord_missing.astype(int)
    out["order_to_report_neg_flag"] = o2r_neg.astype(int)

    # Calendar context from Issue_reported at (available at interaction time)
    out["report_hour"] = rep_dt.dt.hour.astype(float)
    out["report_dow"] = rep_dt.dt.dayofweek.astype(float)

    # Item_price (order metadata; retained with explicit missingness indicator)
    # Final numeric imputation is performed strictly inside the fitted preprocessor.
    price_series = df["Item_price"] if "Item_price" in df.columns else pd.Series(np.nan, index=df.index)
    price_num = pd.to_numeric(price_series, errors="coerce")
    price_num = price_num.where(price_num >= 0, np.nan)
    out["item_price_raw"] = price_num.astype(float)
    out["has_item_price"] = price_num.notna().astype(int)
    out["log_item_price"] = np.log1p(price_num).astype(float)

    # Operational categorical features (missing mapped to explicit sentinel "Unknown")
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            out[col] = df[col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
        else:
            out[col] = "Unknown"

    return out[ALL_PRIMARY_FEATURES]
