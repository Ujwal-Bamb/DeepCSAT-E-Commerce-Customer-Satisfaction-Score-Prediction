"""Streamlit web application for DeepCSAT CSAT Score prediction.

Entry point for both local execution and Streamlit Community Cloud:
    streamlit run app/main.py
"""

from __future__ import annotations

import inspect
import sys
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Callable

import altair as alt
import pandas as pd
import streamlit as st

# Ensure repository root is importable regardless of current working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.predictor import (
    OPTIONAL_RAW_COLUMNS,
    REQUIRED_RAW_COLUMNS,
    DeepCSATPredictor,
)

GITHUB_URL = "https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction"

RATING_DESCRIPTIONS = {
    1: "Very Dissatisfied (severe issue or escalation risk)",
    2: "Dissatisfied (minority class: 1.49% of dataset)",
    3: "Neutral (minority class: 2.98% of dataset)",
    4: "Satisfied (13.06% of dataset)",
    5: "Very Satisfied (majority class: 69.40% of dataset)",
}

# Verified held-out test metrics from the executed 70/15/15 notebook
BASELINE_COMPARISON = pd.DataFrame(
    [
        {"Model": "Logistic Regression (Tuned, C=3.0)", "Accuracy": 0.3976, "Balanced Acc": 0.2789, "Macro F1": 0.2271, "Weighted F1": 0.4674, "Hard MAE (1-5)": 1.3758},
        {"Model": "HistGradientBoosting (Tuned)", "Accuracy": 0.6968, "Balanced Acc": 0.2131, "Macro F1": 0.1904, "Weighted F1": 0.5864, "Hard MAE (1-5)": 0.7481},
        {"Model": "DeepCSAT ANN (Unweighted)", "Accuracy": 0.6934, "Balanced Acc": 0.2215, "Macro F1": 0.2042, "Weighted F1": 0.5942, "Hard MAE (1-5)": 0.7655},
        {"Model": "DeepCSAT ANN (Weighted, Deployed)", "Accuracy": 0.4328, "Balanced Acc": 0.2744, "Macro F1": 0.2362, "Weighted F1": 0.4905, "Hard MAE (1-5)": 1.3337},
    ]
)

PRESET_TICKETS: dict[str, dict[str, Any]] = {
    "Fast Inbound": {
        "rep_date": date(2023, 8, 15),
        "rep_time": time(14, 30),
        "res_date": date(2023, 8, 15),
        "res_time": time(14, 34),
        "include_order_dt": True,
        "ord_date": date(2023, 8, 12),
        "ord_time": time(11, 0),
        "include_price": True,
        "item_price": 899.0,
        "channel_name": "Inbound",
        "category": "Returns",
        "Sub-category": "Reverse Pickup Enquiry",
        "Product_category": "Electronics",
        "Tenure Bucket": "61-90",
        "Agent Shift": "Split",
        "Manager": "Emily Chen",
    },
    "Slow Email": {
        "rep_date": date(2023, 8, 16),
        "rep_time": time(9, 10),
        "res_date": date(2023, 8, 17),
        "res_time": time(15, 40),
        "include_order_dt": True,
        "ord_date": date(2023, 8, 10),
        "ord_time": time(18, 0),
        "include_price": True,
        "item_price": 4599.0,
        "channel_name": "Email",
        "category": "Cancellation",
        "Sub-category": "Order cancel",
        "Product_category": "LifeStyle",
        "Tenure Bucket": "On Job Training",
        "Agent Shift": "Morning",
        "Manager": "Olivia Tan",
    },
    "Missing Order Metadata": {
        "rep_date": date(2023, 8, 18),
        "rep_time": time(16, 0),
        "res_date": date(2023, 8, 18),
        "res_time": time(16, 20),
        "include_order_dt": False,
        "ord_date": date(2023, 8, 10),
        "ord_time": time(9, 0),
        "include_price": False,
        "item_price": 0.0,
        "channel_name": "Outcall",
        "category": "Order Related",
        "Sub-category": "General Enquiry",
        "Product_category": "(Missing / None)",
        "Tenure Bucket": "0-30",
        "Agent Shift": "Evening",
        "Manager": "John Smith",
    },
}

st.set_page_config(
    page_title="DeepCSAT - E-Commerce CSAT Predictor",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle light slate / indigo styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .deepcsat-banner {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(120deg, #0f172a 0%, #3730a3 100%);
        color: #f8fafc;
        margin-bottom: 1.2rem;
    }
    .deepcsat-banner h1 { margin: 0 0 0.25rem 0; font-size: 1.8rem; color: #ffffff; }
    .deepcsat-banner p { margin: 0; color: #e0e7ff; font-size: 0.96rem; }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #4f46e5;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }
    .kpi-cap {
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 0.25rem;
    }
    .sidebar-status {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 3px solid #4f46e5;
        border-radius: 8px;
        padding: 0.7rem 0.85rem;
        font-size: 0.8rem;
        line-height: 1.5;
        color: #334155;
        margin-top: 0.6rem;
    }
    .risk-banner {
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-size: 0.92rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
        border: 1px solid transparent;
    }
    .risk-high { background: #fef2f2; color: #991b1b; border-color: #fecaca; }
    .risk-monitor { background: #fffbeb; color: #92400e; border-color: #fde68a; }
    .risk-low { background: #f0fdf4; color: #166534; border-color: #bbf7d0; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.45rem 0 0.75rem 0; }
    .info-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #f1f5f9;
        color: #334155;
        border: 1px solid #e2e8f0;
    }
    .pill-warn { background: #fffbeb; color: #92400e; border-color: #fde68a; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained DeepCSAT ANN artifacts...")
def load_predictor() -> DeepCSATPredictor:
    """Load and cache the CPU PyTorch ANN predictor once per session."""
    return DeepCSATPredictor(device="cpu")


def render_banner(subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="deepcsat-banner">
            <h1>DeepCSAT: E-Commerce CSAT Prediction</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, caption: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-cap">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_timestamp(d: date, t: time) -> str:
    """Format date + time into DD/MM/YYYY HH:MM expected by build_features()."""
    return datetime.combine(d, t).strftime("%d/%m/%Y %H:%M")


def _safe_index(options: list[str], preferred: str, fallback: int = 0) -> int:
    """Return the index of preferred in options, falling back safely if missing."""
    if not options:
        return 0
    if preferred in options:
        return options.index(preferred)
    return min(max(fallback, 0), len(options) - 1)


def _risk_tier(predicted_csat: int) -> tuple[str, str]:
    """Map predicted CSAT rating (1-5) to a human-readable risk label and CSS class."""
    if predicted_csat <= 2:
        return ("High Risk (CSAT 1-2)", "risk-high")
    if predicted_csat == 3:
        return ("Monitor (CSAT 3)", "risk-monitor")
    return ("Low Risk (CSAT 4-5)", "risk-low")


def _build_sample_template_csv() -> bytes:
    """Generate a synthetic, zero-PII sample CSV template matching required + optional columns."""
    cols = list(REQUIRED_RAW_COLUMNS) + list(OPTIONAL_RAW_COLUMNS)
    sample_rows = [
        {
            "Issue_reported at": "15/08/2023 14:30",
            "issue_responded": "15/08/2023 14:42",
            "channel_name": "Inbound",
            "category": "Returns",
            "Sub-category": "Reverse Pickup Enquiry",
            "Tenure Bucket": "0-30",
            "Agent Shift": "Morning",
            "Manager": "Emily Chen",
            "order_date_time": "10/08/2023 09:00",
            "Item_price": 1299.0,
            "Product_category": "Electronics",
        },
        {
            "Issue_reported at": "16/08/2023 10:15",
            "issue_responded": "16/08/2023 11:05",
            "channel_name": "Email",
            "category": "Cancellation",
            "Sub-category": "Order cancel",
            "Tenure Bucket": "On Job Training",
            "Agent Shift": "Afternoon",
            "Manager": "Olivia Tan",
            "order_date_time": "",
            "Item_price": "",
            "Product_category": "",
        },
    ]
    return pd.DataFrame(sample_rows, columns=cols).to_csv(index=False).encode("utf-8")


def _stretch_kwargs(widget_fn: Callable[..., Any]) -> dict[str, Any]:
    """Use width='stretch' on newer Streamlit (>=1.50), fallback cleanly on older versions."""
    params = inspect.signature(widget_fn).parameters
    if widget_fn is not st.dataframe and "width" in params:
        return {"width": "stretch"}
    if widget_fn is st.dataframe and "width" in params:
        st_ver = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
        if st_ver >= (1, 50):
            return {"width": "stretch"}
    return {"use_container_width": True}


def render_dashboard(predictor: DeepCSATPredictor) -> None:
    render_banner("Pre-survey Customer Satisfaction (CSAT 1-5) estimation powered by a PyTorch ANN.")

    cfg = predictor.config
    m = cfg["test_metrics"]

    col_left, col_right = st.columns([1.45, 1.0])
    with col_left:
        st.subheader("Project Overview")
        st.write(
            "DeepCSAT estimates a customer's likely satisfaction rating (1 to 5) **after** a support "
            "interaction completes but **before** the customer submits a post-interaction survey. "
            "Because post-survey feedback arrives late and only on a subset of tickets, early risk "
            "estimation helps support operations review potentially dissatisfied queues sooner."
        )
        st.info(
            "**Strict leakage prevention:** Post-survey text (`Customer Remarks`), survey timestamps "
            "(`Survey_response_Date`, `survey_lag_hr`), derived flags (`has_remarks`), identifiers "
            "(`Unique id`, `Order_id`), and near-empty `connected_handling_time` (99.72% missing) "
            "are strictly excluded from the trained model and this application."
        )

    with col_right:
        st.subheader("What is CSAT?")
        rating_df = pd.DataFrame(
            [{"CSAT Score": k, "Meaning & Dataset Share": v} for k, v in RATING_DESCRIPTIONS.items()]
        )
        st.dataframe(rating_df, hide_index=True, **_stretch_kwargs(st.dataframe))

    st.divider()
    st.subheader("Verified Held-Out Test Metrics (DeepCSAT ANN - Weighted)")
    st.caption(
        "Evaluated on the untouched 15% test split (12,887 rows) from the 70/15/15 stratified split. "
        "Pre-survey tabular metadata alone carries modest predictive signal on rare middle ratings."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi("Accuracy", f"{m['Accuracy']:.6f}", "Affected by 69.40% class-5 share")
    with c2:
        render_kpi("Balanced Acc", f"{m['Balanced_Acc']:.6f}", "Mean recall across 5 ratings")
    with c3:
        render_kpi("Macro F1", f"{m['Macro_F1']:.6f}", "Primary selection metric")
    with c4:
        render_kpi("Weighted F1", f"{m['Weighted_F1']:.6f}", "Support-weighted test F1")
    with c5:
        render_kpi("Hard Ordinal MAE", f"{m['Ordinal_MAE_Hard_1_5']:.5f}", "Error on original 1-5 scale")

    st.write("")
    st.warning(
        "**Honest performance note:** Because score 5 accounts for 69.40% of tickets while scores 2 "
        "and 3 represent only 1.49% and 2.98%, raw accuracy is strongly affected by class imbalance. "
        "The deployed class-weighted ANN prioritizes minority-class recall and Macro F1 (0.236186) "
        "at the cost of lower raw accuracy (0.432762) and higher hard-label ordinal MAE (1.33367). "
        "Predictions should be treated as noisy triage estimates, not guaranteed customer ratings."
    )

    st.subheader("Baseline Comparison (Untouched 15% Test Split)")
    st.dataframe(BASELINE_COMPARISON, hide_index=True, **_stretch_kwargs(st.dataframe))

    st.subheader("Model Snapshot")
    snap_cols = st.columns(4)
    snap_cols[0].metric("Architecture", cfg["architecture"])
    snap_cols[1].metric("Encoded Inputs", str(cfg["in_dim"]))
    snap_cols[2].metric("Hidden Layers", " -> ".join(str(x) for x in cfg["hidden_dims"]))
    snap_cols[3].metric("Output Classes", f"{cfg['num_classes']} (CSAT 1-5)")


def render_single_prediction(predictor: DeepCSATPredictor) -> None:
    render_banner("Single Ticket Prediction - Estimate pre-survey CSAT score and class probabilities.")
    cat_options = predictor.get_categorical_options()

    if "single_preset" not in st.session_state:
        st.session_state["single_preset"] = PRESET_TICKETS["Fast Inbound"]

    st.caption("Quick ticket presets (prefill form inputs below):")
    p1, p2, p3 = st.columns(3)
    if p1.button("Preset: Fast Inbound", **_stretch_kwargs(st.button)):
        st.session_state["single_preset"] = PRESET_TICKETS["Fast Inbound"]
    if p2.button("Preset: Slow Email", **_stretch_kwargs(st.button)):
        st.session_state["single_preset"] = PRESET_TICKETS["Slow Email"]
    if p3.button("Preset: Missing Order Metadata", **_stretch_kwargs(st.button)):
        st.session_state["single_preset"] = PRESET_TICKETS["Missing Order Metadata"]

    preset = st.session_state["single_preset"]

    with st.form("single_ticket_form"):
        st.subheader("Interaction Timestamps & Order Details")
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            rep_date = st.date_input("Issue reported date", value=preset["rep_date"])
            rep_time = st.time_input("Issue reported time", value=preset["rep_time"])
        with t2:
            res_date = st.date_input("Issue responded date", value=preset["res_date"])
            res_time = st.time_input("Issue responded time", value=preset["res_time"])
        with t3:
            include_order_dt = st.checkbox("Include order date/time (optional)", value=preset["include_order_dt"])
            ord_date = st.date_input("Order date", value=preset["ord_date"], disabled=not include_order_dt)
            ord_time = st.time_input("Order time", value=preset["ord_time"], disabled=not include_order_dt)
        with t4:
            include_price = st.checkbox("Include item price (optional)", value=preset["include_price"])
            item_price_val = st.number_input(
                "Item_price",
                min_value=0.0,
                max_value=500000.0,
                value=float(preset["item_price"]),
                step=50.0,
                disabled=not include_price,
            )

        st.subheader("Operational Routing Metadata")
        r1, r2, r3 = st.columns(3)
        with r1:
            channel_name = st.selectbox(
                "channel_name",
                options=cat_options["channel_name"],
                index=_safe_index(cat_options["channel_name"], preset["channel_name"]),
            )
            category = st.selectbox(
                "category",
                options=cat_options["category"],
                index=_safe_index(cat_options["category"], preset["category"]),
            )
            product_opts = ["(Missing / None)"] + cat_options["Product_category"]
            prod_choice = st.selectbox(
                "Product_category (optional)",
                options=product_opts,
                index=_safe_index(product_opts, preset["Product_category"]),
            )
        with r2:
            sub_category = st.selectbox(
                "Sub-category",
                options=cat_options["Sub-category"],
                index=_safe_index(cat_options["Sub-category"], preset["Sub-category"]),
            )
            tenure_bucket = st.selectbox(
                "Tenure Bucket",
                options=cat_options["Tenure Bucket"],
                index=_safe_index(cat_options["Tenure Bucket"], preset["Tenure Bucket"]),
            )
        with r3:
            agent_shift = st.selectbox(
                "Agent Shift",
                options=cat_options["Agent Shift"],
                index=_safe_index(cat_options["Agent Shift"], preset["Agent Shift"]),
            )
            manager = st.selectbox(
                "Manager",
                options=cat_options["Manager"],
                index=_safe_index(cat_options["Manager"], preset["Manager"]),
            )

        submitted = st.form_submit_button("Predict CSAT Score", type="primary", **_stretch_kwargs(st.form_submit_button))

    if submitted:
        rep_dt = datetime.combine(rep_date, rep_time)
        res_dt = datetime.combine(res_date, res_time)
        if res_dt < rep_dt:
            st.warning(
                "Response timestamp is earlier than reported timestamp. Consistent with the training "
                "pipeline, the negative duration will be treated as invalid (NaN) and flagged rather "
                "than silently clipped."
            )

        record = {
            "Issue_reported at": format_timestamp(rep_date, rep_time),
            "issue_responded": format_timestamp(res_date, res_time),
            "order_date_time": format_timestamp(ord_date, ord_time) if include_order_dt else None,
            "Item_price": float(item_price_val) if include_price else None,
            "channel_name": channel_name,
            "category": category,
            "Sub-category": sub_category,
            "Product_category": None if prod_choice == "(Missing / None)" else prod_choice,
            "Tenure Bucket": tenure_bucket,
            "Agent Shift": agent_shift,
            "Manager": manager,
        }

        try:
            result = predictor.predict_single(record)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        st.divider()
        st.subheader("Prediction Result")
        risk_label, risk_cls = _risk_tier(result["predicted_csat"])
        st.markdown(
            f'<div class="risk-banner {risk_cls}">Triage Tier: {risk_label}</div>',
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        gap = result["expected_rating"] - float(result["predicted_csat"])
        m1.metric("Predicted CSAT Score", f"{result['predicted_csat']} / 5")
        m2.metric("Expected Rating (Weighted Avg)", f"{result['expected_rating']:.2f} / 5", delta=f"{gap:+.2f} vs class")
        m3.metric("Top Class Probability", f"{result['max_confidence'] * 100:.1f}%")

        if result["max_confidence"] < 0.30:
            st.info(
                "**Low-confidence / tight probability spread:** The top class probability is below 30%. "
                "Pre-survey operational metadata alone does not strongly separate this ticket across the five "
                "ratings, so inspect all five class probabilities before acting."
            )

        prob_df = pd.DataFrame(
            {
                "CSAT Rating": [f"Score {k}" for k in range(1, 6)],
                "Probability": [result["probabilities"][k] for k in range(1, 6)],
                "Selected": [k == result["predicted_csat"] for k in range(1, 6)],
                "PercentLabel": [f"{result['probabilities'][k] * 100:.2f}%" for k in range(1, 6)],
            }
        )

        # Interactive Altair chart with hover rule and tooltips
        hover = alt.selection_point(fields=["CSAT Rating"], on="mouseover", clear="mouseout")
        bars = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("CSAT Rating:N", sort=list(prob_df["CSAT Rating"]), title="CSAT Rating"),
                y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.condition(alt.datum.Selected, alt.value("#4f46e5"), alt.value("#94a3b8")),
                opacity=alt.condition(hover, alt.value(1.0), alt.value(0.85)),
                tooltip=[
                    alt.Tooltip("CSAT Rating:N", title="Rating"),
                    alt.Tooltip("PercentLabel:N", title="Share"),
                    alt.Tooltip("Probability:Q", format=".4f", title="Probability"),
                ],
            )
            .add_params(hover)
            .properties(height=280)
        )
        rule = (
            alt.Chart(prob_df)
            .mark_rule(color="#4f46e5", strokeDash=[4, 4])
            .encode(x=alt.X("CSAT Rating:N", sort=list(prob_df["CSAT Rating"])))
            .transform_filter(hover)
        )
        ch_col, tbl_col = st.columns([1.45, 1.0])
        with ch_col:
            st.altair_chart(bars + rule, **_stretch_kwargs(st.altair_chart))
        with tbl_col:
            st.dataframe(
                prob_df[["CSAT Rating", "Probability", "PercentLabel"]].rename(columns={"PercentLabel": "Percentage"}),
                hide_index=True,
                **_stretch_kwargs(st.dataframe),
            )

        st.caption(
            "Disclaimer: Predictions are statistical estimates produced from pre-survey operational "
            "metadata and are not guaranteed customer feedback."
        )


def render_batch_prediction(predictor: DeepCSATPredictor) -> None:
    render_banner("Batch CSV Prediction - Score multiple support tickets safely without post-survey leakage.")

    st.markdown(
        "**Required columns:** `" + "`, `".join(REQUIRED_RAW_COLUMNS) + "`\n\n"
        "**Optional columns:** `" + "`, `".join(OPTIONAL_RAW_COLUMNS) + "`\n\n"
        "Any prohibited post-survey or identifier columns (such as `Customer Remarks`, "
        "`Survey_response_Date`, `Unique id`, or `Order_id`) present in an uploaded file are "
        "**automatically ignored** and excluded from the prediction output."
    )

    st.download_button(
        label="Download sample CSV template",
        data=_build_sample_template_csv(),
        file_name="deepcsat_sample_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload support tickets CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file containing new support-interaction records to generate batch predictions.")
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    if raw_df.empty:
        st.error("The uploaded CSV contains zero rows. Upload a CSV with at least one support ticket record.")
        return

    # Column and leakage summary pills
    present_req = sum(1 for c in REQUIRED_RAW_COLUMNS if c in raw_df.columns)
    present_opt = sum(1 for c in OPTIONAL_RAW_COLUMNS if c in raw_df.columns)
    ignored_cols = [c for c in predictor.prohibited_columns if c in raw_df.columns]
    warn_pill = f'<span class="info-pill pill-warn">Prohibited Ignored: {len(ignored_cols)}</span>' if ignored_cols else '<span class="info-pill">Prohibited Columns: 0</span>'
    st.markdown(
        f'<div class="pill-row">'
        f'<span class="info-pill">Rows: {len(raw_df):,}</span>'
        f'<span class="info-pill">Required: {present_req}/{len(REQUIRED_RAW_COLUMNS)}</span>'
        f'<span class="info-pill">Optional: {present_opt}/{len(OPTIONAL_RAW_COLUMNS)}</span>'
        f'{warn_pill}'
        f'</div>',
        unsafe_allow_html=True,
    )

    try:
        validation_warnings = predictor.validate_raw_dataframe(raw_df)
    except Exception as exc:
        st.error(f"Input validation failed: {exc}")
        return

    for warn in validation_warnings:
        st.warning(warn)

    if st.button("Run Batch Predictions", type="primary"):
        if raw_df.empty:
            st.error("Cannot score an empty DataFrame.")
            return
        try:
            preds = predictor.predict_batch(raw_df, strict_columns=True)
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")
            return

        safe_raw_cols = [c for c in raw_df.columns if c not in predictor.prohibited_columns]
        output_df = pd.concat([raw_df[safe_raw_cols].reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
        output_df["risk_tier"] = output_df["predicted_csat"].apply(lambda x: _risk_tier(int(x))[0])
        st.session_state["batch_output_df"] = output_df

    if "batch_output_df" in st.session_state and not st.session_state["batch_output_df"].empty:
        output_df = st.session_state["batch_output_df"]
        s1, s2, s3 = st.columns(3)
        s1.metric("Rows Scored", f"{len(output_df):,}")
        s2.metric("Mean Predicted CSAT", f"{output_df['predicted_csat'].mean():.2f}")
        s3.metric("Low-CSAT Flagged (1 or 2)", f"{output_df['predicted_csat'].isin([1, 2]).sum():,}")

        dist_df = (
            output_df["predicted_csat"]
            .value_counts()
            .reindex([1, 2, 3, 4, 5], fill_value=0)
            .reset_index()
        )
        dist_df.columns = ["CSAT Rating", "Count"]
        dist_df["CSAT Label"] = "Score " + dist_df["CSAT Rating"].astype(str)
        dist_chart = (
            alt.Chart(dist_df)
            .mark_bar(color="#4f46e5", cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("CSAT Label:N", sort=list(dist_df["CSAT Label"]), title="Predicted CSAT"),
                y=alt.Y("Count:Q", title="Ticket Count"),
                tooltip=["CSAT Label", "Count"],
            )
            .properties(height=250)
        )
        st.altair_chart(dist_chart, **_stretch_kwargs(st.altair_chart))

        st.subheader("Prediction Preview")
        tier_filter = st.selectbox(
            "Filter preview by risk tier",
            options=["All", "High Risk (CSAT 1-2)", "Monitor (CSAT 3)", "Low Risk (CSAT 4-5)"],
            index=0,
        )
        preview_df = output_df if tier_filter == "All" else output_df[output_df["risk_tier"] == tier_filter]
        st.caption(f"Showing {min(len(preview_df), 25)} of {len(preview_df):,} matching rows.")
        st.dataframe(preview_df.head(25), hide_index=True, **_stretch_kwargs(st.dataframe))

        csv_bytes = output_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions CSV",
            data=csv_bytes,
            file_name="deepcsat_predictions.csv",
            mime="text/csv",
            type="primary",
        )
        st.caption(
            "Disclaimer: Predictions are statistical estimates from pre-survey operational metadata "
            "and do not include Customer Remarks or survey data."
        )


def render_model_info(predictor: DeepCSATPredictor) -> None:
    render_banner("Model Architecture, Training Setup, Leakage Prevention, and Known Limitations.")
    cfg = predictor.config
    schema = predictor.schema
    m = cfg["test_metrics"]
    splits = cfg["split_sizes"]
    t_cfg = cfg["training_config"]

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("ANN Architecture")
        st.markdown(
            f"- **Model class:** `{cfg['architecture']}` (`{cfg['model_name']}`)\n"
            f"- **Input dimension:** `{cfg['in_dim']}` encoded features\n"
            f"- **Hidden layers:** `{cfg['hidden_dims'][0]}` -> `{cfg['hidden_dims'][1]}`\n"
            f"- **Normalization:** `BatchNorm1d` after each hidden linear layer\n"
            f"- **Activation:** `{cfg['activation']}`\n"
            f"- **Dropout:** `{cfg['dropout'][0]}` and `{cfg['dropout'][1]}`\n"
            f"- **Output layer:** `{cfg['num_classes']}` logits mapped `0..4` -> CSAT `1..5`\n"
        )
    with c2:
        st.subheader("Training Approach")
        st.markdown(
            f"- **Loss:** `nn.CrossEntropyLoss(weight=class_weights)` (train-only weights)\n"
            f"- **Optimizer:** `AdamW` (`lr={t_cfg['lr']}`, `weight_decay={t_cfg['weight_decay']}`)\n"
            f"- **Scheduler:** `ReduceLROnPlateau` on validation Macro F1\n"
            f"- **Early stopping:** Validation Macro F1 (`patience={t_cfg['patience']}`, `max_epochs={t_cfg['max_epochs']}`)\n"
            f"- **Batch size:** `{t_cfg['batch_size']}` | **Seed:** `{t_cfg['seed']}`\n"
            f"- **Inference device:** CPU (default)\n"
        )

    st.subheader("Stratified Data Split Sizes (85,907 Total Rows)")
    split_df = pd.DataFrame(
        [
            {"Split": "Train", "Rows": splits["train"], "Share": "70.00%", "Role": "Fit preprocessor, class weights, model weights"},
            {"Split": "Validation", "Rows": splits["val"], "Share": "15.00%", "Role": "Hyperparameter selection, LR scheduling, early stopping"},
            {"Split": "Test", "Rows": splits["test"], "Share": "15.00%", "Role": "Untouched final evaluation only"},
        ]
    )
    st.dataframe(split_df, hide_index=True, **_stretch_kwargs(st.dataframe))

    st.subheader("Held-Out Test Metrics")
    metrics_df = pd.DataFrame(
        [
            {"Metric": "Accuracy", "Value": m["Accuracy"]},
            {"Metric": "Balanced Accuracy", "Value": m["Balanced_Acc"]},
            {"Metric": "Macro Precision", "Value": m["Macro_Precision"]},
            {"Metric": "Macro Recall", "Value": m["Macro_Recall"]},
            {"Metric": "Macro F1", "Value": m["Macro_F1"]},
            {"Metric": "Weighted F1", "Value": m["Weighted_F1"]},
            {"Metric": "Hard-Label Ordinal MAE (1-5)", "Value": m["Ordinal_MAE_Hard_1_5"]},
            {"Metric": "Expected-Rating Ordinal MAE (1-5)", "Value": m["Ordinal_MAE_Expected_1_5"]},
        ]
    )
    st.dataframe(metrics_df, hide_index=True, **_stretch_kwargs(st.dataframe))

    st.subheader("Leakage-Prevention Methodology")
    st.markdown(
        "The primary inference pipeline excludes all post-survey fields, identifiers, and near-empty columns:\n\n"
        "- **Excluded fields:** `" + "`, `".join(schema["prohibited_excluded_fields"]) + "`\n"
        "- **Timestamp validation:** Negative `response_time_min` (3,128 rows) and negative `order_to_report_hr` (58 rows) "
        "are treated as invalid (`NaN`) with explicit binary anomaly flags rather than silently clipped.\n"
        "- **Train-only fitting:** All imputers, `StandardScaler`, `OneHotEncoder`, and class weights were fit "
        "strictly on the 70% training split.\n"
        "- **Retrospective EDA separation:** `Customer Remarks` is analyzed only in post-hoc EDA (e.g., Hypothesis 3) "
        "and never enters training, preprocessing, or inference."
    )

    st.subheader("Known Limitations")
    st.markdown(
        "- **Severe class imbalance:** Score 5 makes up 69.40% of rows; scores 2 (1.49%) and 3 (2.98%) are hard to "
        "separate using pre-survey operational metadata alone.\n"
        "- **Modest Macro F1:** Test Macro F1 is 0.236186 (class-weighted ANN). Do not use predictions for automated "
        "customer-facing or personnel decisions without human review.\n"
        "- **Order-metadata timing:** The source CSV does not independently prove system write times for "
        "`Item_price` and `order_date_time`."
    )


def main() -> None:
    st.sidebar.title("DeepCSAT")
    st.sidebar.caption("Pre-Survey CSAT Prediction")
    page = st.sidebar.radio(
        "Navigation",
        options=["Dashboard", "Single Prediction", "Batch Prediction", "Model Information"],
        index=0,
    )
    st.sidebar.markdown(
        """
        <div class="sidebar-status">
            <strong>Model Status: Ready</strong><br/>
            Inference: CPU (PyTorch ANN)<br/>
            Split: 70/15/15 stratified<br/>
            Schema: Leak-free (110 inputs)
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.divider()
    st.sidebar.caption("Author: Ujwal Vinod Bamb")
    st.sidebar.markdown(f"[GitHub Repository]({GITHUB_URL})")

    try:
        predictor = load_predictor()
    except Exception as exc:
        st.error(f"Failed to load DeepCSAT model artifacts: {exc}")
        st.stop()

    if page == "Dashboard":
        render_dashboard(predictor)
    elif page == "Single Prediction":
        render_single_prediction(predictor)
    elif page == "Batch Prediction":
        render_batch_prediction(predictor)
    elif page == "Model Information":
        render_model_info(predictor)


if __name__ == "__main__":
    main()
