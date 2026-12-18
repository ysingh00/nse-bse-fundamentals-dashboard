"""Shared cached loaders, formatting helpers, and UI dialogs for NSE & BSE dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

import db

PRESET_SCREENS = [
    "All companies",
    "Quality compounders",
    "Value + FCF",
    "High growth",
    "Zero promoter pledge",
    "High pledge risk",
]


@st.cache_data(ttl="2m", max_entries=10)
def cached_companies_df() -> pd.DataFrame:
    """Load the full NSE & BSE universe and enriched fundamentals from SQLite."""
    return db.load_companies_df()


@st.cache_data(ttl="1m", max_entries=10)
def cached_sync_stats() -> dict[str, Any]:
    """Load database coverage counts and recent sync runs."""
    return db.get_sync_stats()


@st.cache_data(ttl="5m", max_entries=200)
def cached_company_history(company_key: str) -> pd.DataFrame:
    """Load historical annual/quarterly metrics for one company."""
    return db.load_company_history_df(company_key)


def fmt_num(val: Any, suffix: str = "", prefix: str = "", decimals: int = 2) -> str:
    """Format a scalar metric cleanly or return 'N/A' when missing."""
    if val is None or pd.isna(val):
        return "N/A"
    return f"{prefix}{float(val):,.{decimals}f}{suffix}"


def fmt_cr(val: Any) -> str:
    """Format a ₹ Crore figure with readable scale."""
    if val is None or pd.isna(val):
        return "N/A"
    num = float(val)
    if abs(num) >= 100000:
        return f"₹{num / 100000:,.2f}L Cr"
    return f"₹{num:,.0f} Cr"


def pledge_risk_label(pledge_pct: Any) -> str:
    """Return a non-color-only text status for promoter pledging."""
    if pledge_pct is None or pd.isna(pledge_pct):
        return "Unverified"
    val = float(pledge_pct)
    if val == 0:
        return "Zero pledge"
    if val < 10:
        return f"Low ({val:.2f}%)"
    if val < 25:
        return f"Moderate ({val:.2f}%)"
    return f"High risk ({val:.2f}%)"


def apply_preset_filter(df: pd.DataFrame, preset: str) -> pd.DataFrame:
    """Filter dataframe according to a named preset screen."""
    if df.empty or preset == "All companies":
        return df
    if preset == "Quality compounders":
        return df[
            (df["roe"].fillna(-999) >= 15)
            & (df["roce"].fillna(-999) >= 18)
            & (df["debt_to_equity"].fillna(999) <= 0.5)
            & (df["promoter_pledge_pct"].fillna(0) <= 5)
        ]
    if preset == "Value + FCF":
        return df[
            (df["pe_ratio"].fillna(999) > 0)
            & (df["pe_ratio"].fillna(999) <= 22)
            & (df["free_cash_flow_cr"].fillna(-1) > 0)
            & (df["roe"].fillna(-999) >= 12)
        ]
    if preset == "High growth":
        return df[
            (df["revenue_growth_yoy"].fillna(-999) >= 12)
            & (df["net_profit_growth_yoy"].fillna(-999) >= 15)
        ]
    if preset == "Zero promoter pledge":
        return df[df["promoter_pledge_pct"].notna() & (df["promoter_pledge_pct"] == 0)]
    if preset == "High pledge risk":
        return df[df["promoter_pledge_pct"].fillna(-1) >= 15]
    return df


def card_header(title: str, caption: str | None = None, *, certified: bool = False) -> st.DeltaGenerator:
    """Render a consistent BI card header with right-aligned slot for controls."""
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            badge = " :green-badge[:material/verified: Multi-source]" if certified else ""
            st.markdown(f"**{title}**{badge}")
            if caption:
                st.caption(caption)
        return st.container(horizontal=True, horizontal_alignment="right", width="content")


@st.dialog("Metric definitions & sources", width="medium", position="right", icon=":material/menu_book:")
def metric_definitions_drawer() -> None:
    """Show exact definitions and data sources for all 12 extracted metrics."""
    st.markdown(
        "Fundamentals are merged across **NSE India**, **BSE India**, **Screener.in**, "
        "and **Yahoo Finance** fallback."
    )
    defs = {
        "EPS (₹)": "Trailing 12M or latest fiscal year diluted earnings per share (Screener.in / BSE / Yahoo Finance).",
        "Revenue growth (%)": "TTM or YoY sales growth percentage (Screener.in / Yahoo Finance).",
        "Net profit growth (%)": "TTM or YoY net profit growth percentage (Screener.in / Yahoo Finance).",
        "ROE (%)": "Return on equity percentage (Screener.in / BSE ComHeadernew / Yahoo Finance).",
        "ROCE (%)": "Return on capital employed percentage (Screener.in).",
        "Debt to equity (x)": "Total borrowings divided by (equity capital + reserves) from latest balance sheet.",
        "Operating profit margin (%)": "Operating profit margin (or financing margin % for banks/NBFCs).",
        "P/E ratio": "Stock price-to-earnings ratio (Screener.in / BSE).",
        "P/B ratio": "Current price divided by latest book value per share (Screener.in / BSE).",
        "Free cash flow (₹ Cr)": "Latest fiscal year operating cash flow minus capital expenditure (Screener.in / Yahoo Finance).",
        "Promoter holding (%)": "Latest quarterly promoter & promoter group holding % (NSE SHP master / Screener.in / BSE).",
        "Promoter pledging (%)": "Percentage of promoter holding pledged/encumbered (NSE corporate pledge disclosure & BSE SHP).",
    }
    st.table(defs, border="horizontal", alt="Definitions and data sources for all 12 financial metrics")


@st.dialog("Company quick snapshot", width="large", position="right", icon=":material/monitoring:")
def company_snapshot_drawer(row_dict: dict[str, Any]) -> None:
    """Display a right-side summary card for a company clicked in the screener table."""
    name = row_dict.get("company_name") or "Company"
    sym = row_dict.get("nse_symbol") or row_dict.get("bse_code") or ""
    st.subheader(f"{name}", anchor=False)
    st.caption(
        f"NSE: `{row_dict.get('nse_symbol') or '—'}` · "
        f"BSE: `{row_dict.get('bse_code') or '—'}` · "
        f"ISIN: `{row_dict.get('isin') or '—'}` · "
        f"Sector: {row_dict.get('sector') or row_dict.get('industry') or '—'}"
    )

    with st.grid(3, gap="small", row_height=105):
        st.metric("Market cap", fmt_cr(row_dict.get("market_cap_cr")), border=True, height="stretch")
        st.metric("Current price", fmt_num(row_dict.get("current_price"), prefix="₹"), border=True, height="stretch")
        st.metric("EPS", fmt_num(row_dict.get("eps"), prefix="₹"), border=True, height="stretch")
        st.metric("P/E ratio", fmt_num(row_dict.get("pe_ratio"), suffix="x"), border=True, height="stretch")
        st.metric("P/B ratio", fmt_num(row_dict.get("pb_ratio"), suffix="x"), border=True, height="stretch")
        st.metric("Debt / equity", fmt_num(row_dict.get("debt_to_equity"), suffix="x"), border=True, height="stretch")
        st.metric("ROE", fmt_num(row_dict.get("roe"), suffix="%"), border=True, height="stretch")
        st.metric("ROCE", fmt_num(row_dict.get("roce"), suffix="%"), border=True, height="stretch")
        st.metric("OPM", fmt_num(row_dict.get("opm_pct"), suffix="%"), border=True, height="stretch")
        st.metric("Revenue growth", fmt_num(row_dict.get("revenue_growth_yoy"), suffix="%"), border=True, height="stretch")
        st.metric("Profit growth", fmt_num(row_dict.get("net_profit_growth_yoy"), suffix="%"), border=True, height="stretch")
        st.metric("Free cash flow", fmt_cr(row_dict.get("free_cash_flow_cr")), border=True, height="stretch")
        st.metric("Promoter holding", fmt_num(row_dict.get("promoter_holding_pct"), suffix="%"), border=True, height="stretch")
        st.metric(
            "Promoter pledging",
            fmt_num(row_dict.get("promoter_pledge_pct"), suffix="%"),
            pledge_risk_label(row_dict.get("promoter_pledge_pct")),
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric("Sources", row_dict.get("data_sources") or "—", border=True, height="stretch")

    st.caption(f"Last synced: {row_dict.get('last_synced_at') or 'Not yet enriched'} ({sym})")
    if st.button(
        "Open full company deep dive",
        icon=":material/arrow_forward:",
        type="primary",
        width="stretch",
        key=f"drawer_open_{row_dict.get('company_key')}",
    ):
        st.session_state["selected_company_key"] = row_dict.get("company_key")
        st.switch_page("app_pages/company_detail.py")
