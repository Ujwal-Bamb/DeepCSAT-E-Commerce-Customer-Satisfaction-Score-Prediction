"""Enterprise Streamlit application for DeepCSAT CSAT Score prediction.

Entry point for both local execution and Streamlit Community Cloud:
    streamlit run app/main.py
"""

from __future__ import annotations

import sys
from datetime import date, datetime, time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.predictor import (
    OPTIONAL_RAW_COLUMNS,
    REQUIRED_RAW_COLUMNS,
    DeepCSATPredictor,
)
from app.ui import (
    DEEP_BLUE,
    NAVY,
    inject_enterprise_css,
    render_architecture_flow,
    render_callout,
    render_kpi_card,
    render_page_header,
    render_risk_badge,
    render_section_heading,
    risk_tier,
    stretch_kwargs,
)

GITHUB_URL = "https://github.com/Ujwal-Bamb/DeepCSAT-E-Commerce-Customer-Satisfaction-Score-Prediction"
LIVE_APP_URL = "https://deepcsat-e-commerce-customer-satisfaction-score-prediction-vpk.streamlit.app/"

# Verified Shopzilla dataset CSAT distribution (85,907 total rows)
CSAT_DIST_DATA = pd.DataFrame(
    [
        {"Rating": 1, "Label": "1 - Very Dissatisfied", "Count": 11230, "SharePct": 13.07, "Group": "Minority"},
        {"Rating": 2, "Label": "2 - Dissatisfied", "Count": 1283, "SharePct": 1.49, "Group": "Minority"},
        {"Rating": 3, "Label": "3 - Neutral", "Count": 2558, "SharePct": 2.98, "Group": "Minority"},
        {"Rating": 4, "Label": "4 - Satisfied", "Count": 11219, "SharePct": 13.06, "Group": "Minority"},
        {"Rating": 5, "Label": "5 - Very Satisfied", "Count": 59617, "SharePct": 69.40, "Group": "Majority"},
    ]
)

RATING_SHORT_LABELS = {
    1: "Very Dissatisfied",
    2: "Dissatisfied",
    3: "Neutral",
    4: "Satisfied",
    5: "Very Satisfied",
}

# Verified cross-model test comparison from executed 70/15/15 final notebook
CROSS_MODEL_METRICS = pd.DataFrame(
    [
        {"Model": "Logistic Regression (Tuned)", "Accuracy": 0.3976, "Balanced Acc": 0.2789, "Macro F1": 0.2271, "Weighted F1": 0.4674, "Hard MAE (1-5)": 1.3758},
        {"Model": "HistGradientBoosting (Tuned)", "Accuracy": 0.6968, "Balanced Acc": 0.2131, "Macro F1": 0.1904, "Weighted F1": 0.5864, "Hard MAE (1-5)": 0.7481},
        {"Model": "DeepCSAT ANN (Unweighted)", "Accuracy": 0.6934, "Balanced Acc": 0.2215, "Macro F1": 0.2042, "Weighted F1": 0.5942, "Hard MAE (1-5)": 0.7655},
        {"Model": "DeepCSAT ANN (Weighted, Deployed)", "Accuracy": 0.4328, "Balanced Acc": 0.2744, "Macro F1": 0.2362, "Weighted F1": 0.4905, "Hard MAE (1-5)": 1.3337},
    ]
)

st.set_page_config(
    page_title="DeepCSAT | Intelligent Customer Satisfaction Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_enterprise_css()


@st.cache_resource(show_spinner="Loading trained DeepCSAT ANN artifacts...")
def load_predictor() -> DeepCSATPredictor:
    """Load and cache the CPU PyTorch ANN predictor once per session."""
    return DeepCSATPredictor(device="cpu")


def format_timestamp(d: date, t: time) -> str:
    """Format date and time into DD/MM/YYYY HH:MM expected by build_features()."""
    return datetime.combine(d, t).strftime("%d/%m/%Y %H:%M")


def _safe_index(options: list[str], preferred: str, fallback: int = 0) -> int:
    """Return the index of preferred in options, falling back safely if absent."""
    if not options:
        return 0
    if preferred in options:
        return options.index(preferred)
    return min(max(fallback, 0), len(options) - 1)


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


def render_overview_dashboard(predictor: DeepCSATPredictor) -> None:
    cfg = predictor.config
    m = cfg["test_metrics"]

    render_page_header(
        eyebrow="Executive Overview",
        title="DeepCSAT: Intelligent Customer Satisfaction Analytics",
        description=(
            "AI-powered pre-survey customer satisfaction (CSAT 1-5) estimation for e-commerce support "
            "operations. Predictions are generated after a support interaction completes and before "
            "the customer submits a post-interaction survey."
        ),
    )

    render_section_heading(
        "Verified Held-Out Test KPIs",
        "Untouched 15% test split (12,887 rows) from the stratified 70/15/15 split - DeepCSAT ANN (Weighted).",
    )
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Test Accuracy", f"{m['Accuracy']:.6f}", "Lower due to class weighting")
    with k2:
        render_kpi_card("Balanced Accuracy", f"{m['Balanced_Acc']:.6f}", "Mean recall across 5 classes")
    with k3:
        render_kpi_card("Macro F1", f"{m['Macro_F1']:.6f}", "Primary selection metric", accent=True)
    with k4:
        render_kpi_card("Weighted F1", f"{m['Weighted_F1']:.6f}", "Support-weighted F1 score")
    with k5:
        render_kpi_card("Hard Ordinal MAE", f"{m['Ordinal_MAE_Hard_1_5']:.5f}", "1-5 rating scale error")

    st.write("")
    left, right = st.columns([1.35, 1.0])
    with left:
        render_section_heading(
            "Dataset CSAT Class Distribution",
            "85,907 Shopzilla support records. Score 5 represents 69.40% while scores 2 and 3 are rare.",
        )
        dist_chart = (
            alt.Chart(CSAT_DIST_DATA)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Label:N", sort=list(CSAT_DIST_DATA["Label"]), title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Count:Q", title="Support Tickets"),
                color=alt.Color(
                    "Group:N",
                    scale=alt.Scale(domain=["Majority", "Minority"], range=[NAVY, "#64748b"]),
                    legend=alt.Legend(title="Class Share", orient="top-right"),
                ),
                tooltip=[
                    alt.Tooltip("Label:N", title="CSAT Rating"),
                    alt.Tooltip("Count:Q", format=",", title="Tickets"),
                    alt.Tooltip("SharePct:Q", format=".2f", title="Share (%)"),
                ],
            )
            .properties(height=275)
            .configure_axis(gridColor="#e2e8f0", domainColor="#cbd5e1")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(dist_chart, **stretch_kwargs(st.altair_chart))

    with right:
        render_section_heading(
            "Business Context",
            "Why pre-survey estimation requires honest interpretation.",
        )
        st.markdown(
            """
            <div class="dc-card">
                <div class="dc-card-title">Why Early Estimation Matters</div>
                <p>Post-ticket surveys arrive late and capture only a fraction of dissatisfied buyers.
                Pre-survey scoring gives QA reviewers an early, structured triage signal across active queues.</p>
                <div class="dc-card-title" style="margin-top:0.85rem;">How Support Teams Use Outputs</div>
                <p>Outputs are intended to rank tickets for human review (High Risk, Monitor, Low Risk),
                not to trigger automated customer-facing actions or employee evaluations.</p>
                <div class="dc-card-title" style="margin-top:0.85rem;">Why Class Imbalance Matters</div>
                <p>Because score 5 dominates 69.40% of records, raw accuracy rewards predicting 5. The deployed
                class-weighted ANN favors minority-class recall and Macro F1 (0.236186) over raw accuracy.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_callout(
        "Data Leakage Safeguards",
        "Strict pre-survey integrity is enforced across training and inference. Post-survey text "
        "(Customer Remarks), survey timestamps (Survey_response_Date, survey_lag_hr), derived flags "
        "(has_remarks), identifiers (Unique id, Order_id), and near-empty connected_handling_time (99.72% missing) "
        "are excluded from the primary model and stripped automatically during batch scoring.",
        tone="blue",
    )
    render_callout(
        "Honest Estimate Disclaimer",
        "Pre-survey operational metadata alone carries modest signal on rare middle ratings (scores 2 and 3). "
        "Every prediction is a probabilistic triage estimate rather than a guaranteed customer rating.",
        tone="amber",
    )


def render_single_prediction(predictor: DeepCSATPredictor) -> None:
    render_page_header(
        eyebrow="Inference Workspace",
        title="Single Ticket Prediction",
        description=(
            "Enter operational metadata for a completed support interaction to generate a pre-survey "
            "CSAT estimate (1-5) and full five-class probability distribution."
        ),
    )
    cat_options = predictor.get_categorical_options()

    with st.form("single_ticket_form"):
        render_section_heading("A. Interaction Timestamps", "Required reported and responded date/time values.")
        t1, t2 = st.columns(2)
        with t1:
            dt_a1, dt_a2 = st.columns(2)
            with dt_a1:
                rep_date = st.date_input("Issue reported date", value=date(2023, 8, 15))
            with dt_a2:
                rep_time = st.time_input("Issue reported time", value=time(14, 30))
        with t2:
            dt_b1, dt_b2 = st.columns(2)
            with dt_b1:
                res_date = st.date_input("Issue responded date", value=date(2023, 8, 15))
            with dt_b2:
                res_time = st.time_input("Issue responded time", value=time(14, 42))

        st.divider()
        render_section_heading("B. Order Information (Optional)", "Leave unchecked if ticket is not linked to an order lookup.")
        o1, o2 = st.columns(2)
        with o1:
            include_order_dt = st.checkbox("Include order date/time", value=True)
            od1, od2 = st.columns(2)
            with od1:
                ord_date = st.date_input("Order date", value=date(2023, 8, 10), disabled=not include_order_dt)
            with od2:
                ord_time = st.time_input("Order time", value=time(9, 0), disabled=not include_order_dt)
        with o2:
            include_price = st.checkbox("Include item price", value=True)
            item_price_val = st.number_input(
                "Item_price",
                min_value=0.0,
                max_value=500000.0,
                value=1299.0,
                step=50.0,
                disabled=not include_price,
                help="Raw item price; log1p transformed and scaled inside preprocessor.joblib.",
            )

        st.divider()
        render_section_heading("C. Operational Routing Metadata", "Dropdown options reflect the fitted OneHotEncoder categories.")
        r1, r2, r3 = st.columns(3)
        with r1:
            channel_name = st.selectbox(
                "channel_name",
                options=cat_options["channel_name"],
                index=_safe_index(cat_options["channel_name"], "Inbound"),
            )
            category = st.selectbox(
                "category",
                options=cat_options["category"],
                index=_safe_index(cat_options["category"], "Returns"),
            )
            product_opts = ["(Missing / None)"] + cat_options["Product_category"]
            prod_choice = st.selectbox(
                "Product_category (optional)",
                options=product_opts,
                index=_safe_index(product_opts, "Electronics"),
            )
        with r2:
            sub_category = st.selectbox(
                "Sub-category",
                options=cat_options["Sub-category"],
                index=_safe_index(cat_options["Sub-category"], "Reverse Pickup Enquiry"),
            )
            tenure_bucket = st.selectbox(
                "Tenure Bucket",
                options=cat_options["Tenure Bucket"],
                index=_safe_index(cat_options["Tenure Bucket"], "0-30"),
            )
        with r3:
            agent_shift = st.selectbox(
                "Agent Shift",
                options=cat_options["Agent Shift"],
                index=_safe_index(cat_options["Agent Shift"], "Morning"),
            )
            manager = st.selectbox(
                "Manager",
                options=cat_options["Manager"],
                index=_safe_index(cat_options["Manager"], "Emily Chen"),
            )

        st.write("")
        submitted = st.form_submit_button("Generate CSAT Prediction", type="primary", **stretch_kwargs(st.form_submit_button))

    if not submitted:
        return

    rep_dt = datetime.combine(rep_date, rep_time)
    res_dt = datetime.combine(res_date, res_time)
    if res_dt < rep_dt:
        render_callout(
            "Timestamp Validation Warning",
            "Response timestamp precedes reported timestamp. Matching the training pipeline, the negative "
            "duration is treated as invalid (NaN) and flagged rather than silently clipped.",
            tone="amber",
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

    pred = result["predicted_csat"]
    exp_r = result["expected_rating"]
    top_p = result["max_confidence"]
    gap = exp_r - float(pred)

    st.write("")
    render_section_heading("Prediction Result", "Outputs reflect the exact probabilities produced by model.pt on CPU.")
    render_risk_badge(pred)

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Predicted CSAT Score", f"{pred} / 5", RATING_SHORT_LABELS[pred], accent=True)
    with c2:
        render_kpi_card("Expected Rating", f"{exp_r:.2f} / 5", f"Delta vs predicted class: {gap:+.2f}")
    with c3:
        render_kpi_card("Top Class Probability", f"{top_p * 100:.1f}%", "Softmax probability for winning class")

    if top_p < 0.30:
        render_callout(
            "Low-Confidence / Tight Probability Spread",
            "The winning class probability is below 30%. Operational metadata alone does not strongly "
            "separate this ticket across the five ratings, so review all five class probabilities before acting.",
            tone="amber",
        )

    prob_df = pd.DataFrame(
        {
            "CSAT Rating": [f"{k} - {RATING_SHORT_LABELS[k]}" for k in range(1, 6)],
            "Probability": [result["probabilities"][k] for k in range(1, 6)],
            "Percent": [f"{result['probabilities'][k] * 100:.2f}%" for k in range(1, 6)],
            "Selected": [k == pred for k in range(1, 6)],
        }
    )
    st.write("")
    ch_col, tbl_col = st.columns([1.45, 1.0])
    with ch_col:
        prob_chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("CSAT Rating:N", sort=list(prob_df["CSAT Rating"]), title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.condition(alt.datum.Selected, alt.value(DEEP_BLUE), alt.value("#94a3b8")),
                tooltip=[
                    alt.Tooltip("CSAT Rating:N", title="Rating"),
                    alt.Tooltip("Percent:N", title="Share"),
                    alt.Tooltip("Probability:Q", format=".4f", title="Probability"),
                ],
            )
            .properties(height=275)
            .configure_axis(gridColor="#e2e8f0", domainColor="#cbd5e1")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(prob_chart, **stretch_kwargs(st.altair_chart))
    with tbl_col:
        st.dataframe(prob_df[["CSAT Rating", "Probability", "Percent"]], hide_index=True, **stretch_kwargs(st.dataframe))

    st.caption(
        "Interpretation note: Predictions are statistical estimates from pre-survey operational metadata "
        "and are not guaranteed customer feedback."
    )


def render_batch_prediction(predictor: DeepCSATPredictor) -> None:
    render_page_header(
        eyebrow="Batch Processing Workspace",
        title="Batch CSV Prediction",
        description=(
            "Upload a CSV file containing multiple support-interaction records for bulk scoring. "
            "Prohibited post-survey columns and identifiers are automatically ignored and excluded from output."
        ),
    )

    spec_col, tpl_col = st.columns([1.65, 0.75])
    with spec_col:
        st.markdown(
            f"""
            <div class="dc-card">
                <div class="dc-card-title">CSV Format Requirements</div>
                <p><strong>Required columns:</strong> <code>{", ".join(REQUIRED_RAW_COLUMNS)}</code></p>
                <p style="margin-bottom:0;"><strong>Optional columns:</strong> <code>{", ".join(OPTIONAL_RAW_COLUMNS)}</code></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tpl_col:
        st.write("")
        st.download_button(
            label="Download sample CSV template",
            data=_build_sample_template_csv(),
            file_name="deepcsat_sample_template.csv",
            mime="text/csv",
            **stretch_kwargs(st.download_button),
        )
        st.caption("Synthetic zero-PII example rows matching the exact required schema.")

    uploaded = st.file_uploader("Upload support tickets CSV", type=["csv"])
    if uploaded is None:
        render_callout(
            "Ready for Upload",
            "Select a CSV file with support-interaction metadata to validate columns, preview inputs, and run batch inference.",
            tone="neutral",
        )
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    if raw_df.empty:
        st.error("The uploaded CSV contains zero rows. Upload a CSV with at least one support ticket record.")
        return

    render_section_heading(
        "Uploaded Input Preview",
        f"Loaded {len(raw_df):,} rows and {raw_df.shape[1]} columns. Showing up to 10 preview rows.",
    )
    st.dataframe(raw_df.head(10), hide_index=True, **stretch_kwargs(st.dataframe))

    try:
        validation_warnings = predictor.validate_raw_dataframe(raw_df)
    except Exception as exc:
        st.error(f"Input validation failed: {exc}")
        return

    for warn in validation_warnings:
        render_callout("Leakage Guardrail Active", warn, tone="amber")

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
        pred_out = preds.reset_index(drop=True)
        pred_out["risk_tier"] = pred_out["predicted_csat"].apply(lambda x: risk_tier(int(x))[0])
        output_df = pd.concat([raw_df[safe_raw_cols].reset_index(drop=True), pred_out], axis=1)

        st.write("")
        render_section_heading("Processing Summary", "Batch inference completed on CPU using model.pt and preprocessor.joblib.")
        s1, s2, s3 = st.columns(3)
        with s1:
            render_kpi_card("Rows Scored", f"{len(output_df):,}", "Total validated records")
        with s2:
            render_kpi_card("Mean Predicted CSAT", f"{output_df['predicted_csat'].mean():.2f}", "Average across batch (1-5)", accent=True)
        with s3:
            flagged = int(output_df["predicted_csat"].isin([1, 2]).sum())
            render_kpi_card("Low-CSAT Flagged", f"{flagged:,}", "Predicted ratings 1 or 2")

        dist_df = (
            output_df["predicted_csat"]
            .value_counts()
            .reindex([1, 2, 3, 4, 5], fill_value=0)
            .reset_index()
        )
        dist_df.columns = ["Rating", "Count"]
        dist_df["Label"] = dist_df["Rating"].apply(lambda r: f"{r} - {RATING_SHORT_LABELS[int(r)]}")
        st.write("")
        dist_chart = (
            alt.Chart(dist_df)
            .mark_bar(color=DEEP_BLUE, cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Label:N", sort=list(dist_df["Label"]), title="Predicted CSAT Rating", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Count:Q", title="Ticket Count"),
                tooltip=[alt.Tooltip("Label:N", title="Rating"), alt.Tooltip("Count:Q", format=",", title="Tickets")],
            )
            .properties(height=250)
            .configure_axis(gridColor="#e2e8f0", domainColor="#cbd5e1")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(dist_chart, **stretch_kwargs(st.altair_chart))

        render_section_heading(
            "Generated Predictions Preview",
            "Predicted columns (predicted_csat, probabilities, expected_rating, risk_tier) are appended after safe input columns.",
        )
        st.dataframe(output_df.head(25), hide_index=True, **stretch_kwargs(st.dataframe))

        csv_bytes = output_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions CSV",
            data=csv_bytes,
            file_name="deepcsat_predictions.csv",
            mime="text/csv",
            type="primary",
        )
        st.caption("Disclaimer: Batch predictions are statistical estimates from pre-survey operational metadata only.")


def render_model_intelligence(predictor: DeepCSATPredictor) -> None:
    cfg = predictor.config
    schema = predictor.schema
    m = cfg["test_metrics"]
    splits = cfg["split_sizes"]
    t_cfg = cfg["training_config"]

    render_page_header(
        eyebrow="Technical Governance",
        title="Model Intelligence",
        description=(
            "Complete specification of the deployed DeepCSATNet PyTorch ANN, training methodology, "
            "stratified split design, cross-model evaluation, leakage protections, and known limitations."
        ),
    )

    render_section_heading("Primary Inference Pipeline", "Single reusable feature builder shared identically between training and inference.")
    render_architecture_flow([
        "Raw Ticket Metadata",
        "build_features() (features.py)",
        "preprocessor.joblib (110 features)",
        "DeepCSATNet (model.pt, CPU)",
        "CSAT 1-5 + 5 Probabilities",
    ])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="dc-card">
                <div class="dc-card-title">ANN Architecture ({cfg['architecture']})</div>
                <ul>
                    <li><strong>Input dimension:</strong> {cfg['in_dim']} encoded features</li>
                    <li><strong>Hidden layers:</strong> {cfg['hidden_dims'][0]} -&gt; {cfg['hidden_dims'][1]}</li>
                    <li><strong>Normalization:</strong> BatchNorm1d after each hidden linear layer</li>
                    <li><strong>Activation:</strong> {cfg['activation']}</li>
                    <li><strong>Dropout:</strong> {cfg['dropout'][0]} and {cfg['dropout'][1]}</li>
                    <li><strong>Output classes:</strong> {cfg['num_classes']} logits (0..4 -&gt; CSAT 1..5)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="dc-card">
                <div class="dc-card-title">Training Methodology</div>
                <ul>
                    <li><strong>Loss function:</strong> CrossEntropyLoss with train-only class weights</li>
                    <li><strong>Optimizer:</strong> AdamW (lr={t_cfg['lr']}, weight_decay={t_cfg['weight_decay']})</li>
                    <li><strong>LR scheduler:</strong> ReduceLROnPlateau on validation Macro F1</li>
                    <li><strong>Early stopping:</strong> Validation Macro F1 (patience={t_cfg['patience']}, max_epochs={t_cfg['max_epochs']})</li>
                    <li><strong>Batch size &amp; seed:</strong> {t_cfg['batch_size']} | seed={t_cfg['seed']}</li>
                    <li><strong>Inference safety:</strong> CPU device, weights_only=True loading</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_heading("Stratified Data Split (85,907 Total Rows)", "Preprocessors, scalers, encoders, and class weights are fit strictly on training data.")
    split_df = pd.DataFrame(
        [
            {"Split": "Train", "Rows": splits["train"], "Share": "70.00%", "Role": "Fit imputer, scaler, encoder, class weights, model weights"},
            {"Split": "Validation", "Rows": splits["val"], "Share": "15.00%", "Role": "Model selection, LR scheduling, early stopping"},
            {"Split": "Test", "Rows": splits["test"], "Share": "15.00%", "Role": "Untouched final evaluation only"},
        ]
    )
    st.dataframe(split_df, hide_index=True, **stretch_kwargs(st.dataframe))

    render_section_heading("Cross-Model Test Evaluation", "All three model families evaluated on the exact same leak-free 70/15/15 split.")
    st.dataframe(CROSS_MODEL_METRICS, hide_index=True, **stretch_kwargs(st.dataframe))

    cm1, cm2 = st.columns(2)
    with cm1:
        f1_chart = (
            alt.Chart(CROSS_MODEL_METRICS)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=DEEP_BLUE)
            .encode(
                x=alt.X("Model:N", sort=None, title=None, axis=alt.Axis(labelAngle=-18)),
                y=alt.Y("Macro F1:Q", scale=alt.Scale(domain=[0, 0.35])),
                tooltip=["Model", alt.Tooltip("Macro F1:Q", format=".4f")],
            )
            .properties(height=240, title="Test Macro F1 (Higher is Better)")
            .configure_axis(gridColor="#e2e8f0", domainColor="#cbd5e1")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(f1_chart, **stretch_kwargs(st.altair_chart))
    with cm2:
        mae_chart = (
            alt.Chart(CROSS_MODEL_METRICS)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=NAVY)
            .encode(
                x=alt.X("Model:N", sort=None, title=None, axis=alt.Axis(labelAngle=-18)),
                y=alt.Y("Hard MAE (1-5):Q", scale=alt.Scale(domain=[0, 1.8])),
                tooltip=["Model", alt.Tooltip("Hard MAE (1-5):Q", format=".4f")],
            )
            .properties(height=240, title="Hard-Label Ordinal MAE 1-5 (Lower is Better)")
            .configure_axis(gridColor="#e2e8f0", domainColor="#cbd5e1")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(mae_chart, **stretch_kwargs(st.altair_chart))

    render_section_heading("Data Leakage Prevention & Known Limitations", "Transparent governance record for academic and technical review.")
    l1, l2 = st.columns(2)
    with l1:
        st.markdown(
            f"""
            <div class="dc-card">
                <div class="dc-card-title">Excluded Leakage &amp; Identifier Fields</div>
                <p><code>{", ".join(schema["prohibited_excluded_fields"])}</code></p>
                <p>Negative <code>response_time_min</code> (3,128 rows) and negative <code>order_to_report_hr</code>
                (58 rows) are converted to NaN with explicit anomaly flags instead of silent clipping.
                <code>Customer Remarks</code> is used strictly in retrospective EDA (e.g., Hypothesis 3).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with l2:
        st.markdown(
            f"""
            <div class="dc-card">
                <div class="dc-card-title">Known Limitations</div>
                <ul>
                    <li><strong>Modest Macro F1 ({m['Macro_F1']:.6f}):</strong> Not production-proven for automated decisions.</li>
                    <li><strong>Severe imbalance:</strong> Scores 2 (1.49%) and 3 (2.98%) are difficult to separate pre-survey.</li>
                    <li><strong>Metadata timing:</strong> CSV export alone does not prove database write times for order fields.</li>
                    <li><strong>Expected-rating MAE:</strong> {m['Ordinal_MAE_Expected_1_5']:.6f} vs hard MAE {m['Ordinal_MAE_Hard_1_5']:.5f}.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="dc-brand">
                <div class="dc-brand-mark">Enterprise Analytics</div>
                <div class="dc-brand-title">DeepCSAT</div>
                <div class="dc-brand-sub">Intelligent Customer Satisfaction Analytics for e-commerce support operations.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            options=[
                "Overview Dashboard",
                "Single Ticket Prediction",
                "Batch Prediction",
                "Model Intelligence",
            ],
            index=0,
            label_visibility="collapsed",
        )
        st.markdown(
            """
            <div class="dc-side-meta">
                <strong>Model:</strong> DeepCSATNet (PyTorch ANN)<br/>
                <strong>Runtime:</strong> CPU | scikit-learn 1.7.1<br/>
                <strong>Author:</strong> Ujwal Vinod Bamb<br/>
                <strong>Context:</strong> Individual Capstone
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(f"[GitHub Repository]({GITHUB_URL})")
        st.markdown(f"[Live App URL]({LIVE_APP_URL})")

    try:
        predictor = load_predictor()
    except Exception as exc:
        st.error(f"Failed to load DeepCSAT model artifacts: {exc}")
        st.stop()

    if page == "Overview Dashboard":
        render_overview_dashboard(predictor)
    elif page == "Single Ticket Prediction":
        render_single_prediction(predictor)
    elif page == "Batch Prediction":
        render_batch_prediction(predictor)
    elif page == "Model Intelligence":
        render_model_intelligence(predictor)


if __name__ == "__main__":
    main()
