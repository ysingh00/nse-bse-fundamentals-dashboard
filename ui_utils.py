"""Shared cached loaders, formatting helpers, and UI dialogs for NSE & BSE dashboard."""

from __future__ import annotations

from datetime import datetime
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


def build_yf_ticker(nse_symbol: Any, bse_code: Any) -> str:
    """Return a Yahoo Finance ticker (.NS preferred, else .BO) for an equity row."""
    nse = str(nse_symbol or "").strip().upper()
    if nse and nse != "NAN":
        return f"{nse}.NS"
    bse = str(bse_code or "").strip()
    if bse.endswith(".0"):
        bse = bse[:-2]
    if bse and bse.upper() != "NAN":
        return f"{bse}.BO"
    return ""


def price_trend_label(pct_change: Any) -> str:
    """Return a non-color-only up/down indicator label for a % price change."""
    if pct_change is None or pd.isna(pct_change):
        return "—"
    val = float(pct_change)
    if val > 0:
        return "▲ Up"
    if val < 0:
        return "▼ Down"
    return "— Flat"


@st.cache_data(ttl="60s", max_entries=50)
def cached_live_quotes(tickers: tuple[str, ...]) -> tuple[dict[str, dict[str, float]], str]:
    """Fetch latest price, previous close, and % change for a batch of Yahoo Finance tickers."""
    unique_tickers = list(dict.fromkeys(t for t in tickers if t))
    fetched_at = datetime.now().strftime("%H:%M:%S")
    if not unique_tickers:
        return {}, fetched_at

    quotes: dict[str, dict[str, float]] = {}
    try:
        import yfinance as yf

        data = yf.download(
            unique_tickers,
            period="5d",
            interval="1d",
            progress=False,
            threads=True,
            auto_adjust=False,
        )
        if data is None or data.empty or "Close" not in data:
            return {}, fetched_at

        close_df = data["Close"]
        if isinstance(close_df, pd.Series):
            series = close_df.dropna()
            if len(series) >= 1:
                last_p = float(series.iloc[-1])
                prev_p = float(series.iloc[-2]) if len(series) >= 2 else last_p
                chg = last_p - prev_p
                pct = (chg / prev_p * 100.0) if prev_p > 0 else 0.0
                quotes[unique_tickers[0]] = {
                    "price": round(last_p, 2),
                    "prev_close": round(prev_p, 2),
                    "change": round(chg, 2),
                    "pct_change": round(pct, 2),
                }
        else:
            for tk in unique_tickers:
                if tk not in close_df.columns:
                    continue
                series = close_df[tk].dropna()
                if series.empty:
                    continue
                last_p = float(series.iloc[-1])
                prev_p = float(series.iloc[-2]) if len(series) >= 2 else last_p
                chg = last_p - prev_p
                pct = (chg / prev_p * 100.0) if prev_p > 0 else 0.0
                quotes[tk] = {
                    "price": round(last_p, 2),
                    "prev_close": round(prev_p, 2),
                    "change": round(chg, 2),
                    "pct_change": round(pct, 2),
                }
    except Exception:
        return quotes, fetched_at

    return quotes, fetched_at


def enrich_df_with_live_quotes(
    df: pd.DataFrame, *, max_symbols: int = 50
) -> tuple[pd.DataFrame, int, str]:
    """Attach live_price, price_change_pct, and price_trend columns for the top matching rows."""
    out = df.copy()
    if out.empty:
        out["live_price"] = pd.Series(dtype="float64")
        out["price_change_pct"] = pd.Series(dtype="float64")
        out["price_trend"] = pd.Series(dtype="object")
        return out, 0, ""

    if "nse_symbol" in out.columns:
        nse_vals = out["nse_symbol"]
    elif "symbol" in out.columns:
        nse_vals = out["symbol"]
    else:
        nse_vals = [None] * len(out)

    bse_vals = out["bse_code"] if "bse_code" in out.columns else [None] * len(out)
    fallback_vals = out["current_price"] if "current_price" in out.columns else [None] * len(out)

    had_yf_ticker = "yf_ticker" in out.columns
    out["yf_ticker"] = [
        build_yf_ticker(nse, bse)
        for nse, bse in zip(nse_vals, bse_vals)
    ]

    # Pick top rows by market cap (or all if <= max_symbols) to keep page loads snappy.
    if len(out) <= max_symbols:
        target_tickers = tuple(dict.fromkeys(t for t in out["yf_ticker"] if t))
    elif "market_cap_cr" in out.columns:
        ranked = out.sort_values("market_cap_cr", ascending=False, na_position="last")
        target_tickers = tuple(dict.fromkeys(t for t in ranked["yf_ticker"] if t))[:max_symbols]
    else:
        target_tickers = tuple(dict.fromkeys(t for t in out["yf_ticker"] if t))[:max_symbols]

    quotes, fetched_at = cached_live_quotes(target_tickers)

    live_prices: list[float | None] = []
    pct_changes: list[float | None] = []
    trends: list[str] = []
    live_count = 0

    for tk, fallback_p in zip(out["yf_ticker"], fallback_vals):
        q = quotes.get(tk)
        if q is not None:
            live_prices.append(q["price"])
            pct_changes.append(q["pct_change"])
            trends.append(price_trend_label(q["pct_change"]))
            live_count += 1
        else:
            fp = float(fallback_p) if fallback_p is not None and pd.notna(fallback_p) else None
            live_prices.append(fp)
            pct_changes.append(None)
            trends.append("—")

    out["live_price"] = live_prices
    out["price_change_pct"] = pct_changes
    out["price_trend"] = trends
    if not had_yf_ticker:
        out = out.drop(columns=["yf_ticker"], errors="ignore")
    return out, live_count, fetched_at


def apply_price_change_style(styler: Any, cols: Any) -> Any:
    """Apply green/red text styling for price_change_pct and price_trend on an existing Styler."""

    def _color_pct(val: Any) -> str:
        if val is None or pd.isna(val):
            return ""
        num = float(val)
        if num > 0:
            return "color: #16A34A; font-weight: 600;"
        if num < 0:
            return "color: #DC2626; font-weight: 600;"
        return "color: #71727F;"

    def _color_trend(val: Any) -> str:
        s = str(val or "")
        if "Up" in s:
            return "color: #16A34A; font-weight: 600;"
        if "Down" in s:
            return "color: #DC2626; font-weight: 600;"
        return "color: #71727F;"

    col_set = set(cols)
    if "price_change_pct" in col_set:
        styler = styler.map(_color_pct, subset=["price_change_pct"])
    if "price_trend" in col_set:
        styler = styler.map(_color_trend, subset=["price_trend"])
    return styler


def style_price_change_cells(df: pd.DataFrame) -> Any:
    """Apply green/red text styling to price_change_pct and price_trend columns only."""
    return apply_price_change_style(df.style, df.columns)


@st.cache_data(ttl="10m", max_entries=30)
def cached_batch_signals(tickers: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Compute BUY / SELL / HOLD indicator verdicts for a batch of Yahoo Finance tickers."""
    import paper_trading as pt

    unique_tickers = list(dict.fromkeys(t for t in tickers if t))
    if not unique_tickers:
        return {}

    out: dict[str, dict[str, Any]] = {}
    try:
        import yfinance as yf

        data = yf.download(
            unique_tickers,
            period="1y",
            interval="1d",
            progress=False,
            threads=True,
            auto_adjust=False,
            group_by="ticker",
        )
        if data is None or data.empty:
            return out

        for tk in unique_tickers:
            try:
                if len(unique_tickers) == 1:
                    sub = data
                elif isinstance(data.columns, pd.MultiIndex) and tk in data.columns.get_level_values(0):
                    sub = data[tk]
                else:
                    continue
                if sub is None or sub.empty or "Close" not in sub.columns:
                    continue
                sub = sub.dropna(subset=["Close"])
                if len(sub) < 30:
                    continue
                _, info = pt.compute_trading_indicators(sub)
                score = int(info.get("score", 50))
                if score >= 60:
                    action = "BUY"
                elif score <= 40:
                    action = "SELL"
                else:
                    action = "HOLD"
                out[tk] = {"action": action, "score": score, "verdict": info.get("verdict", action)}
            except Exception:
                continue
    except Exception:
        return out
    return out


def enrich_df_with_action_signals(
    df: pd.DataFrame, *, max_symbols: int = 50
) -> pd.DataFrame:
    """Attach action_signal (BUY/SELL/HOLD), action_badge list, and signal_score to a stock df."""
    out = df.copy()
    if out.empty:
        out["action_signal"] = pd.Series(dtype="object")
        out["action_badge"] = pd.Series(dtype="object")
        out["signal_score"] = pd.Series(dtype="float64")
        return out

    if "yf_ticker" in out.columns:
        tk_vals = out["yf_ticker"].fillna("").astype(str).tolist()
    else:
        if "nse_symbol" in out.columns:
            nse_vals = out["nse_symbol"]
        elif "symbol" in out.columns:
            nse_vals = out["symbol"]
        else:
            nse_vals = [None] * len(out)
        bse_vals = out["bse_code"] if "bse_code" in out.columns else [None] * len(out)
        tk_vals = [build_yf_ticker(n, b) for n, b in zip(nse_vals, bse_vals)]

    target_tickers = tuple(dict.fromkeys(t for t in tk_vals if t))[:max_symbols]
    sigs = cached_batch_signals(target_tickers)

    actions: list[str] = []
    badges: list[list[str]] = []
    scores: list[int | None] = []
    for tk in tk_vals:
        s = sigs.get(tk)
        if s:
            actions.append(str(s["action"]))
            badges.append([str(s["action"])])
            scores.append(int(s["score"]))
        else:
            actions.append("HOLD")
            badges.append(["HOLD"])
            scores.append(None)

    out["action_signal"] = actions
    out["action_badge"] = badges
    out["signal_score"] = scores
    return out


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

    yf_tk = build_yf_ticker(row_dict.get("nse_symbol"), row_dict.get("bse_code"))
    live_quotes, fetched_at = cached_live_quotes((yf_tk,)) if yf_tk else ({}, "")
    q = live_quotes.get(yf_tk) if yf_tk else None
    display_price = q["price"] if q else row_dict.get("current_price")
    delta_val: float | str | None = None
    delta_desc: str | None = None
    if q is not None:
        if q["pct_change"] == 0:
            delta_val = 0
            delta_desc = f"Flat vs ₹{q['prev_close']:,.2f} · {fetched_at}"
        else:
            delta_val = f"{q['pct_change']:+.2f}%"
            delta_desc = f"vs ₹{q['prev_close']:,.2f} · {fetched_at}"

    with st.grid(3, gap="small", row_height=105):
        st.metric("Market cap", fmt_cr(row_dict.get("market_cap_cr")), border=True, height="stretch")
        st.metric(
            "Live price" if q else "Current price",
            fmt_num(display_price, prefix="₹"),
            delta=delta_val,
            delta_description=delta_desc,
            border=True,
            height="stretch",
        )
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
