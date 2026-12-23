"""Shared cached loaders, formatting helpers, and UI dialogs for NSE & BSE dashboard."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote, urlsplit

import pandas as pd
import streamlit as st

import confluence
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


@st.cache_data(ttl="30m", max_entries=100)
def cached_5y_price_history(nse_symbol: str, bse_code: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch and cache up to 5 years of daily OHLCV history and DMA indicators."""
    return confluence.fetch_5y_price_history(nse_symbol=nse_symbol or None, bse_code=bse_code or None)


@st.cache_data(ttl="5m", max_entries=100)
def cached_stock_institutional_activity(
    nse_symbol: str, bse_code: str, isin: str
) -> dict[str, pd.DataFrame]:
    """Fetch recent bulk/block deals and promoter pledges for a company from nse_dashboard.db."""
    return confluence.load_stock_institutional_activity(
        nse_symbol=nse_symbol or None,
        bse_code=bse_code or None,
        isin=isin or None,
    )


def get_app_origin() -> str:
    """Return the running app's scheme + host[:port] origin when available."""
    try:
        current_url = getattr(st.context, "url", None)
        if current_url:
            parts = urlsplit(str(current_url))
            if parts.scheme and parts.netloc:
                return f"{parts.scheme}://{parts.netloc}"
    except Exception:
        pass
    return ""


def build_company_detail_url(company_key: str) -> str:
    """Build a direct URL to open the company's full report & 5Y trend in a new tab/window."""
    origin = get_app_origin()
    encoded = quote(str(company_key or "").strip(), safe="")
    return f"{origin}/company_detail?company={encoded}" if origin else f"/company_detail?company={encoded}"


def _signed_pct_colored(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    num = float(val)
    if num > 0:
        return f":green[{num:+.1f}%]"
    if num < 0:
        return f":red[{num:+.1f}%]"
    return "0.0%"


def render_5y_price_trend_section(
    row_dict: dict[str, Any],
    *,
    compact: bool = False,
    key_prefix: str = "cd",
) -> None:
    """Render an interactive 5-year daily price trend chart with 50/200 DMA and returns."""
    nse_sym = str(row_dict.get("nse_symbol") or "").strip()
    bse_code = str(row_dict.get("bse_code") or "").strip()
    name = str(row_dict.get("company_name") or nse_sym or bse_code or "Company")
    ck = str(row_dict.get("company_key") or nse_sym or bse_code or "stock")

    price_df, meta = cached_5y_price_history(nse_sym, bse_code)
    if price_df.empty:
        st.info(
            f"5-year daily price chart unavailable for **{name}** ({meta.get('status')}). "
            "Make sure the machine has internet access to Yahoo Finance.",
            icon=":material/show_chart:",
        )
        return

    hdr = card_header(
        f"5-year price trend ({meta['ticker']})",
        f"Daily adjusted close from {meta['start_date']} to {meta['end_date']} ({meta['years_covered']} yrs) · Blue = Price · Green = 50 DMA · Amber = 200 DMA",
    )
    horizon = hdr.segmented_control(
        "Price horizon",
        ["6M", "1Y", "3Y", "5Y"],
        default="5Y",
        required=True,
        label_visibility="collapsed",
        key=f"{key_prefix}_horizon_{ck}",
    )

    days_map = {"6M": 183, "1Y": 365, "3Y": 365 * 3, "5Y": 365 * 6}
    max_dt = pd.to_datetime(price_df["date"].iloc[-1])
    cutoff_str = (max_dt - pd.Timedelta(days=days_map[str(horizon)])).strftime("%Y-%m-%d")
    view_df = price_df[price_df["date"] >= cutoff_str].copy()
    if view_df.empty:
        view_df = price_df.copy()

    start_p = float(view_df["Close"].iloc[0])
    end_p = float(view_df["Close"].iloc[-1])
    horizon_ret = round((end_p - start_p) / start_p * 100.0, 1) if start_p > 0 else 0.0
    view_high = float(view_df["Close"].max())
    view_low = float(view_df["Close"].min())

    trend_txt = str(meta["trend_label"])
    if "Strong uptrend" in trend_txt or "Above 50 DMA" in trend_txt:
        trend_badge = f":green-badge[:material/trending_up: {trend_txt}]"
    elif "Downtrend" in trend_txt or "Below" in trend_txt:
        trend_badge = f":red-badge[:material/trending_down: {trend_txt}]"
    else:
        trend_badge = f":orange-badge[:material/swap_horiz: {trend_txt}]"

    st.markdown(trend_badge)

    with st.grid(4, gap="small", row_height=96):
        st.metric(
            f"{horizon} price return",
            _signed_pct_colored(horizon_ret),
            f"₹{start_p:,.1f} → ₹{end_p:,.1f}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "5Y CAGR (annualized)",
            _signed_pct_colored(meta.get("cagr_pct")),
            f"5Y total: {meta['return_total_pct']:+.1f}%",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "1Y / 3Y return",
            _signed_pct_colored(meta.get("return_1y_pct")),
            f"3Y: {fmt_num(meta.get('return_3y_pct'), suffix='%', decimals=1)}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            f"{horizon} high / low",
            f"₹{view_high:,.1f}",
            f"Low ₹{view_low:,.1f} ({meta['pct_from_high']:+.1f}% off 5Y Hi)",
            delta_color="off",
            border=True,
            height="stretch",
        )

    chart_h = 240 if compact else 340
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "₹%,.2f"},
            "grid": {"left": 60, "right": 24, "top": 34, "bottom": 48},
            "dataset": {"source": view_df[["date", "Close", "DMA 50", "DMA 200"]]},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "scale": True},
            "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 4}],
            "series": [
                {
                    "type": "line",
                    "name": "Close Price",
                    "showSymbol": False,
                    "itemStyle": {"color": "#2563EB"},
                    "lineStyle": {"width": 2.2, "color": "#2563EB"},
                    "areaStyle": {"opacity": 0.12, "color": "#2563EB"},
                    "encode": {"x": "date", "y": "Close"},
                },
                {
                    "type": "line",
                    "name": "50 DMA",
                    "showSymbol": False,
                    "itemStyle": {"color": "#10B981"},
                    "lineStyle": {"width": 1.5, "color": "#10B981"},
                    "encode": {"x": "date", "y": "DMA 50"},
                },
                {
                    "type": "line",
                    "name": "200 DMA",
                    "showSymbol": False,
                    "itemStyle": {"color": "#F59E0B"},
                    "lineStyle": {"width": 1.6, "type": "dashed", "color": "#F59E0B"},
                    "encode": {"x": "date", "y": "DMA 200"},
                },
            ],
        },
        height=chart_h,
        key=f"{key_prefix}_price_5y_{ck}_{horizon}",
        alt=f"{horizon} daily price trend with 50-day and 200-day moving averages for {name}, returning {horizon_ret:+.1f}%",
    )

    if not compact:
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "compact"},
                "grid": {"left": 60, "right": 24, "top": 10, "bottom": 24},
                "dataset": {"source": view_df[["date", "Volume"]]},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Daily Volume",
                        "itemStyle": {"color": "#6366F1"},
                        "encode": {"x": "date", "y": "Volume"},
                    }
                ],
            },
            height=120,
            key=f"{key_prefix}_vol_5y_{ck}_{horizon}",
            alt=f"{horizon} daily traded volume for {name}",
        )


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
    st.divider()
    render_5y_price_trend_section(row_dict, compact=True, key_prefix="drawer")

    btn_c1, btn_c2 = st.columns(2)
    detail_url = build_company_detail_url(str(row_dict.get("company_key") or ""))
    btn_c1.link_button(
        "Open full report in new window",
        url=detail_url,
        icon=":material/open_in_new:",
        type="primary",
        width="stretch",
    )
    if btn_c2.button(
        "Open in this tab",
        icon=":material/arrow_forward:",
        type="secondary",
        width="stretch",
        key=f"drawer_open_{row_dict.get('company_key')}",
    ):
        ck = row_dict.get("company_key")
        st.session_state["selected_company_key"] = ck
        if ck:
            st.session_state["company"] = ck
        st.switch_page("app_pages/company_detail.py")
