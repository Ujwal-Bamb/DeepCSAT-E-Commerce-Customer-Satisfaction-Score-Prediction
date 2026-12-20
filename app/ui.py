"""Shared enterprise design system and reusable UI components for DeepCSAT.

Provides consistent colors, typography, spacing, cards, badges, callouts,
and version-safe Streamlit layout helpers without external dependencies.
"""

from __future__ import annotations

import html
import inspect
from typing import Any, Callable

import streamlit as st

# Design tokens (navy, deep blue, white, subtle neutral greys)
NAVY = "#0f172a"
DEEP_BLUE = "#1d4ed8"
SLATE_900 = "#0f172a"
SLATE_700 = "#334155"
SLATE_500 = "#64748b"
SLATE_200 = "#e2e8f0"
SLATE_100 = "#f1f5f9"
BG_PAGE = "#f8fafc"
BG_CARD = "#ffffff"


def inject_enterprise_css() -> None:
    """Inject cohesive enterprise SaaS CSS across all DeepCSAT pages."""
    st.markdown(
        f"""
        <style>
        /* Global canvas and typography */
        html, body, [class*="css"] {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif;
            color: {SLATE_900};
        }}
        .stApp {{
            background-color: {BG_PAGE};
        }}
        .block-container {{
            max-width: 1220px;
            padding-top: 1.75rem;
            padding-bottom: 3rem;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {NAVY};
            border-right: 1px solid #1e293b;
        }}
        section[data-testid="stSidebar"] * {{
            color: #e2e8f0;
        }}
        section[data-testid="stSidebar"] a {{
            color: #93c5fd !important;
            text-decoration: none;
            font-weight: 500;
        }}
        section[data-testid="stSidebar"] a:hover {{
            text-decoration: underline;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            padding: 0.45rem 0.65rem;
            border-radius: 8px;
            margin-bottom: 0.2rem;
            transition: background-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: rgba(255, 255, 255, 0.07);
        }}

        /* Brand block in sidebar */
        .dc-brand {{
            padding: 0.25rem 0 0.9rem 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.22);
            margin-bottom: 1rem;
        }}
        .dc-brand-mark {{
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #93c5fd;
            margin-bottom: 0.25rem;
        }}
        .dc-brand-title {{
            font-size: 1.35rem;
            font-weight: 700;
            color: #ffffff !important;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}
        .dc-brand-sub {{
            font-size: 0.8rem;
            color: #94a3b8 !important;
            margin-top: 0.25rem;
            line-height: 1.4;
        }}
        .dc-side-meta {{
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
            font-size: 0.78rem;
            line-height: 1.55;
            margin-top: 0.75rem;
        }}
        .dc-side-meta strong {{
            color: #f8fafc !important;
        }}

        /* Page header / hero */
        .dc-header {{
            background: {BG_CARD};
            border: 1px solid {SLATE_200};
            border-left: 4px solid {DEEP_BLUE};
            border-radius: 12px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .dc-eyebrow {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {DEEP_BLUE};
            margin-bottom: 0.3rem;
        }}
        .dc-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {SLATE_900};
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }}
        .dc-desc {{
            font-size: 0.93rem;
            color: {SLATE_500};
            margin: 0;
            line-height: 1.5;
            max-width: 78ch;
        }}

        /* Section heading */
        .dc-section-title {{
            font-size: 1.05rem;
            font-weight: 650;
            color: {SLATE_900};
            margin: 1.15rem 0 0.15rem 0;
            letter-spacing: -0.01em;
        }}
        .dc-section-sub {{
            font-size: 0.85rem;
            color: {SLATE_500};
            margin: 0 0 0.75rem 0;
        }}

        /* KPI cards */
        .dc-kpi {{
            background: {BG_CARD};
            border: 1px solid {SLATE_200};
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .dc-kpi-label {{
            font-size: 0.72rem;
            font-weight: 650;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {SLATE_500};
            margin-bottom: 0.35rem;
        }}
        .dc-kpi-value {{
            font-size: 1.4rem;
            font-weight: 700;
            color: {SLATE_900};
            letter-spacing: -0.02em;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .dc-kpi-note {{
            font-size: 0.76rem;
            color: {SLATE_500};
            margin-top: 0.3rem;
            line-height: 1.35;
        }}
        .dc-kpi-accent {{
            border-top: 3px solid {DEEP_BLUE};
        }}

        /* Surface cards */
        .dc-card {{
            background: {BG_CARD};
            border: 1px solid {SLATE_200};
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            margin-bottom: 0.85rem;
        }}
        .dc-card-title {{
            font-size: 0.9rem;
            font-weight: 650;
            color: {SLATE_900};
            margin-bottom: 0.45rem;
        }}
        .dc-card p, .dc-card li {{
            font-size: 0.86rem;
            color: {SLATE_700};
            line-height: 1.55;
        }}

        /* Callout strip */
        .dc-callout {{
            border-radius: 9px;
            padding: 0.8rem 1rem;
            font-size: 0.84rem;
            line-height: 1.5;
            margin: 0.65rem 0 0.95rem 0;
            border: 1px solid {SLATE_200};
            background: {SLATE_100};
            color: {SLATE_700};
        }}
        .dc-callout-blue {{
            background: #eff6ff;
            border-color: #bfdbfe;
            color: #1e3a8a;
        }}
        .dc-callout-amber {{
            background: #fffbeb;
            border-color: #fde68a;
            color: #78350f;
        }}
        .dc-callout strong {{
            font-weight: 650;
        }}

        /* Triage pill badges */
        .dc-pill {{
            display: inline-block;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            margin-bottom: 0.55rem;
        }}
        .dc-pill-high {{ background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }}
        .dc-pill-monitor {{ background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }}
        .dc-pill-low {{ background: #f0fdf4; color: #166534; border: 1px solid #bbf7d0; }}

        /* Subtle architecture flow pills */
        .dc-flow {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem;
            margin: 0.5rem 0 0.85rem 0;
        }}
        .dc-flow-step {{
            background: {SLATE_100};
            border: 1px solid {SLATE_200};
            border-radius: 8px;
            padding: 0.45rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: {SLATE_900};
        }}
        .dc-flow-arrow {{
            color: {SLATE_500};
            font-size: 0.85rem;
            font-weight: 700;
        }}

        /* Native Streamlit form / metric / button polish */
        div[data-testid="stForm"] {{
            background: {BG_CARD};
            border: 1px solid {SLATE_200};
            border-radius: 12px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        div[data-testid="stMetric"] {{
            background: {BG_CARD};
            border: 1px solid {SLATE_200};
            border-radius: 10px;
            padding: 0.8rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        button[kind="primary"] {{
            background-color: {DEEP_BLUE} !important;
            border-color: {DEEP_BLUE} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}
        button[kind="primary"]:hover {{
            background-color: #1e40af !important;
            border-color: #1e40af !important;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid {SLATE_200};
            border-radius: 10px;
            overflow: hidden;
        }}
        @media (max-width: 768px) {{
            .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
            .dc-header {{ padding: 1rem 1.1rem; }}
            .dc-title {{ font-size: 1.3rem; }}
            .dc-kpi-value {{ font-size: 1.2rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow: str, title: str, description: str) -> None:
    """Render a consistent enterprise page header card."""
    st.markdown(
        f"""
        <div class="dc-header">
            <div class="dc-eyebrow">{html.escape(eyebrow)}</div>
            <h1 class="dc-title">{html.escape(title)}</h1>
            <p class="dc-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str = "") -> None:
    """Render a clean section title and optional helper caption."""
    sub_html = f'<div class="dc-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="dc-section-title">{html.escape(title)}</div>{sub_html}',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, note: str = "", accent: bool = False) -> None:
    """Render a uniform KPI card with optional top blue accent."""
    cls = "dc-kpi dc-kpi-accent" if accent else "dc-kpi"
    note_html = f'<div class="dc-kpi-note">{html.escape(note)}</div>' if note else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="dc-kpi-label">{html.escape(label)}</div>
            <div class="dc-kpi-value">{html.escape(value)}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_callout(title: str, body: str, tone: str = "neutral") -> None:
    """Render a subtle callout strip (neutral, blue, or amber)."""
    tone_cls = {
        "blue": "dc-callout dc-callout-blue",
        "amber": "dc-callout dc-callout-amber",
    }.get(tone, "dc-callout")
    st.markdown(
        f'<div class="{tone_cls}"><strong>{html.escape(title)}:</strong> {html.escape(body)}</div>',
        unsafe_allow_html=True,
    )


def render_architecture_flow(steps: list[str]) -> None:
    """Render a clean horizontal inference flow indicator."""
    parts: list[str] = []
    for idx, step in enumerate(steps):
        if idx > 0:
            parts.append('<span class="dc-flow-arrow">-&gt;</span>')
        parts.append(f'<span class="dc-flow-step">{html.escape(step)}</span>')
    st.markdown(f'<div class="dc-flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def risk_tier(predicted_csat: int) -> tuple[str, str]:
    """Map predicted CSAT score (1-5) to a triage label and pill CSS class."""
    if predicted_csat <= 2:
        return ("High Risk (CSAT 1-2)", "dc-pill-high")
    if predicted_csat == 3:
        return ("Monitor (CSAT 3)", "dc-pill-monitor")
    return ("Low Risk (CSAT 4-5)", "dc-pill-low")


def render_risk_badge(predicted_csat: int) -> None:
    """Render a subtle pill badge for the predicted triage tier."""
    label, cls = risk_tier(predicted_csat)
    st.markdown(f'<span class="dc-pill {cls}">Triage Tier: {html.escape(label)}</span>', unsafe_allow_html=True)


def stretch_kwargs(widget_fn: Callable[..., Any]) -> dict[str, Any]:
    """Use width='stretch' on Streamlit >=1.50, falling back cleanly on older 1.46.x."""
    params = inspect.signature(widget_fn).parameters
    if widget_fn is not st.dataframe and "width" in params:
        return {"width": "stretch"}
    if widget_fn is st.dataframe and "width" in params:
        st_ver = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
        if st_ver >= (1, 50):
            return {"width": "stretch"}
    return {"use_container_width": True}
