"""Unified Intraday Confluence Screener joining FII/DII bulk deals, fundamentals, and 5-min technicals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import confluence
import ui_utils

GRADE_OPTIONS = [
    "A+ High Confluence",
    "A Strong Setup",
    "B Watchlist",
    "C Low Conviction",
    "Avoid / Trap",
]
GRADE_COLORS = ["green", "blue", "orange", "gray", "red"]

DIRECTION_OPTIONS = ["Long bias", "Short bias", "Avoid (Churn)"]
DIRECTION_COLORS = ["green", "red", "orange"]

SIGNAL_OPTIONS = [
    "Bullish ORB + VWAP",
    "Bullish VWAP pullback",
    "Bullish aligned",
    "Overbought (wait pullback)",
    "Oversold (bounce risk)",
    "Bearish ORB breakdown",
    "Bearish aligned",
    "Neutral / choppy",
    "Not scanned",
    "Unavailable",
]
SIGNAL_COLORS = [
    "green",
    "green",
    "green",
    "orange",
    "orange",
    "red",
    "red",
    "gray",
    "gray",
    "gray",
]

PLEDGE_ACTION_OPTIONS = ["Unpledge", "Pledge", "Invocation"]
PLEDGE_ACTION_COLORS = ["green", "orange", "red"]


def _style_signed_flow(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    num = float(val)
    if num > 0:
        return "color: #16a34a; font-weight: 600;"
    if num < 0:
        return "color: #dc2626; font-weight: 600;"
    return ""


def _style_vs_deal_vwap(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    num = float(val)
    if -1.0 <= num <= 4.5:
        return "color: #16a34a; font-weight: 600;"
    if num > 8.0:
        return "color: #d97706; font-weight: 600;"
    if num < -4.0:
        return "color: #dc2626; font-weight: 600;"
    return ""


def _style_rsi(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    num = float(val)
    if 50.0 <= num <= 72.0:
        return "color: #16a34a; font-weight: 600;"
    if num > 74.0 or num < 28.0:
        return "color: #d97706; font-weight: 600;"
    return "color: #dc2626; font-weight: 600;"


def _style_vol_spike(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    num = float(val)
    if num >= 1.5:
        return "color: #16a34a; font-weight: 700;"
    if num >= 1.2:
        return "color: #2563eb; font-weight: 600;"
    return ""


def _style_quality_pct(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    num = float(val)
    if num >= 15.0:
        return "color: #16a34a; font-weight: 600;"
    if num < 0.0:
        return "color: #dc2626; font-weight: 600;"
    return ""


def _regime_colored_label(regime: str) -> str:
    if regime == "Bullish tailwind":
        return f":green[{regime}]"
    if regime == "Bearish headwind":
        return f":red[{regime}]"
    if regime == "DII-supported":
        return f":blue[{regime}]"
    return f":orange[{regime}]"


def _signed_cr_colored(val: float) -> str:
    if val > 0:
        return f":green[₹{val:+,.0f} Cr]"
    if val < 0:
        return f":red[₹{val:+,.0f} Cr]"
    return f"₹{val:,.0f} Cr"


def _render_5m_indicator_badges(tech_sum: dict[str, Any], selected_meta: dict[str, Any]) -> None:
    """Render color-coded status badges for every key 5-minute intraday indicator."""
    ltp = float(tech_sum["live_ltp"])
    vwap = float(tech_sum["vwap"])
    ema9 = float(tech_sum["ema9"])
    ema20 = float(tech_sum["ema20"])
    rsi = float(tech_sum["rsi14"])
    vol_x = float(tech_sum["vol_spike_x"])
    orh = float(tech_sum["orh_15m"])
    orl = float(tech_sum["orl_15m"])

    vwap_badge = (
        f":green-badge[:material/arrow_upward: Above VWAP ({tech_sum['vs_vwap_pct']:+.2f}%)]"
        if ltp >= vwap
        else f":red-badge[:material/arrow_downward: Below VWAP ({tech_sum['vs_vwap_pct']:+.2f}%)]"
    )
    ema_badge = (
        f":green-badge[:material/trending_up: 9 EMA ({ema9:,.1f}) > 20 EMA ({ema20:,.1f})]"
        if ema9 >= ema20
        else f":red-badge[:material/trending_down: 9 EMA ({ema9:,.1f}) < 20 EMA ({ema20:,.1f})]"
    )
    if 50.0 <= rsi <= 74.0:
        rsi_badge = f":green-badge[:material/speed: RSI {rsi:.1f} · Bullish zone]"
    elif rsi > 74.0:
        rsi_badge = f":orange-badge[:material/warning: RSI {rsi:.1f} · Overbought]"
    elif rsi < 28.0:
        rsi_badge = f":orange-badge[:material/warning: RSI {rsi:.1f} · Oversold]"
    else:
        rsi_badge = f":red-badge[:material/speed: RSI {rsi:.1f} · Bearish zone]"

    if vol_x >= 1.5:
        vol_badge = f":green-badge[:material/bar_chart: Volume {vol_x:.2f}x · Confirmed spike]"
    elif vol_x >= 1.15:
        vol_badge = f":blue-badge[:material/bar_chart: Volume {vol_x:.2f}x · Active]"
    else:
        vol_badge = f":gray-badge[:material/bar_chart: Volume {vol_x:.2f}x · Quiet]"

    if ltp > orh:
        orb_badge = f":green-badge[:material/north_east: Above 15m ORH (₹{orh:,.2f})]"
    elif ltp < orl:
        orb_badge = f":red-badge[:material/south_east: Below 15m ORL (₹{orl:,.2f})]"
    else:
        orb_badge = f":blue-badge[:material/unfold_less: Inside 15m ORB (₹{orl:,.2f}–₹{orh:,.2f})]"

    badges = [vwap_badge, ema_badge, rsi_badge, vol_badge, orb_badge]

    deal_vwap = selected_meta.get("buy_vwap")
    if deal_vwap and pd.notna(deal_vwap) and float(deal_vwap) > 0:
        dv = float(deal_vwap)
        diff_pct = (ltp - dv) / dv * 100.0
        if -1.0 <= diff_pct <= 5.0:
            badges.append(f":green-badge[:material/account_balance: Near Inst. VWAP ₹{dv:,.2f} ({diff_pct:+.1f}%)]")
        elif diff_pct > 5.0:
            badges.append(f":orange-badge[:material/account_balance: Extended vs Inst. VWAP ₹{dv:,.2f} ({diff_pct:+.1f}%)]")
        else:
            badges.append(f":red-badge[:material/account_balance: Below Inst. VWAP ₹{dv:,.2f} ({diff_pct:+.1f}%)]")

    st.markdown(" ".join(badges))


@st.cache_data(ttl="2m", max_entries=6)
def _cached_confluence(fii_db_str: str | None) -> dict[str, Any]:
    path = Path(fii_db_str) if fii_db_str else None
    return confluence.build_confluence_dataset(fii_db_path=path)


@st.cache_data(ttl="2m", max_entries=20)
def _cached_watchlist_scan(tickers: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    return confluence.scan_watchlist_technicals(list(tickers), max_workers=4)


@st.cache_data(ttl="2m", max_entries=40)
def _cached_single_5m(yf_ticker: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    return confluence.fetch_intraday_indicators(yf_ticker)


@st.dialog("Intraday confluence playbook", width="medium", position="right", icon=":material/menu_book:")
def _confluence_guide_drawer() -> None:
    st.markdown(
        "This screener combines **pre-market institutional flow + fundamental quality** with "
        "**live 5-minute intraday indicators**. Indicators measure probability—not guaranteed profits. "
        "Always use a hard stop-loss."
    )
    rules = {
        "Color guide": ":green-badge[Bullish / Sweet spot] :orange-badge[Caution / Extended] :red-badge[Bearish / Trap] :blue-badge[Neutral / Active]",
        "Step 1 · Macro bias": "Check 3-day FII/FPI + DII cash net flows. Favor longs during bullish tailwinds.",
        "Step 2 · Institutional deals": "Filter for Bullish Flow or Mixed (Inst. Buy) from FIIs/MFs. Exclude Prop/HFT churn.",
        "Step 3 · Fundamental shield": "Require MCap ≥ ₹1,000 Cr, positive ROE/ROCE, healthy growth, and low/zero pledging.",
        "Step 4 · Anchor VWAP": "Compare CMP vs Institutional Buy VWAP. Best entries are -1% to +4.5% vs deal VWAP; avoid chasing >10% extended.",
        "Step 5 · Live 5m trigger": "After 09:30 IST, wait for price > Intraday VWAP, 9 EMA > 20 EMA, RSI 50–74, and Volume Spike > 1.5x.",
        "Step 6 · Risk sizing": "Risk max 1%–2% of capital per trade with a hard broker stop-loss and minimum 1:1.5 to 1:2 R:R.",
    }
    st.table(rules, border="horizontal", alt="Six-step intraday confluence checklist, color legend, and risk management rules")


# Session state defaults
st.session_state.setdefault("ic_fii_db_override", "")
st.session_state.setdefault("ic_direction", "All setups")
st.session_state.setdefault("ic_pools", ["Bulk / Block Deal", "Quality Momentum (52W Hi)"])
st.session_state.setdefault("ic_hide_traps", True)
st.session_state.setdefault("ic_min_mcap", 1000.0)
st.session_state.setdefault("ic_min_score", 55)
st.session_state.setdefault("ic_scan_limit", "Top 10")
st.session_state.setdefault("ic_tech_cache", {})
st.session_state.setdefault("ic_selected_symbol", None)
st.session_state.setdefault("ic_bottom_tab", "Promoter pledge alerts")

# Header
with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("Intraday confluence screener", icon=":material/bolt:", anchor=False)
        st.caption(
            "Unifies FII/DII bulk deals, promoter pledges, company fundamentals, and live 5-minute VWAP / EMA / RSI triggers."
        )
    header_actions = st.container(horizontal=True, horizontal_alignment="right", width="content")
    if header_actions.button("Playbook", icon=":material/menu_book:", type="tertiary"):
        _confluence_guide_drawer()
    if header_actions.button("Reload DBs", icon=":material/refresh:", type="tertiary"):
        st.cache_data.clear()
        st.session_state["ic_tech_cache"] = {}
        st.rerun()

# Sidebar controls
with st.sidebar:
    st.subheader("Confluence filters", anchor=False)
    direction_choice = st.segmented_control(
        "Directional bias",
        ["All setups", "Long bias", "Short bias", "Traps / churn"],
        required=True,
        key="ic_direction",
    )
    pool_choice = st.pills(
        "Candidate sources",
        ["Bulk / Block Deal", "Quality Momentum (52W Hi)"],
        selection_mode="multi",
        key="ic_pools",
    )
    hide_traps = st.toggle(
        "Hide prop/HFT churn & loss-makers",
        key="ic_hide_traps",
        help="Automatically filter out Two-Way/Churn prop-desk stocks and loss-making companies.",
    )
    min_mcap = st.number_input(
        "Min market cap (₹ Cr)",
        min_value=0.0,
        step=500.0,
        key="ic_min_mcap",
        help="Keep intraday trades in liquid mid/large-cap stocks.",
    )
    min_score = st.slider(
        "Min confluence score",
        min_value=0,
        max_value=100,
        step=5,
        key="ic_min_score",
    )
    scan_limit_label = st.segmented_control(
        "Live 5m scan size",
        ["Top 5", "Top 10", "Top 15"],
        required=True,
        key="ic_scan_limit",
    )
    st.divider()
    db_exp = st.expander("Database paths", icon=":material/database:", on_change="rerun")
    if db_exp.open:
        with db_exp:
            st.text_input(
                "Optional FII/DII DB path",
                key="ic_fii_db_override",
                placeholder="Auto-detected nse_dashboard.db",
                help="Leave blank to auto-detect nse-fii-dii-dashboard/data/nse_dashboard.db.",
            )

override_str = str(st.session_state.get("ic_fii_db_override") or "").strip() or None
bundle = _cached_confluence(override_str)
fii_db_detected = bundle["fii_db_path"]
flows_df: pd.DataFrame = bundle["flows_df"]
macro: dict[str, Any] = bundle["macro_summary"]
raw_conf: pd.DataFrame = bundle["confluence_df"]
pledge_alerts_df: pd.DataFrame = bundle["pledge_alerts_df"]

if not fii_db_detected:
    st.warning(
        "Could not locate `nse_dashboard.db` automatically. Showing Quality Momentum setups from "
        "`fundamentals.db` only—expand **Database paths** in the sidebar to point to `nse_dashboard.db`.",
        title="FII / DII bulk-deals database not connected",
        icon=":material/warning:",
    )

# Macro KPI Row (color-coded values + non-color text)
high_conf_count = (
    int(raw_conf["setup_grade"].isin(["A+ High Confluence", "A Strong Setup"]).sum())
    if not raw_conf.empty
    else 0
)
trap_count = int((raw_conf["setup_grade"] == "Avoid / Trap").sum()) if not raw_conf.empty else 0

with st.grid(4, gap="medium", row_height=120):
    st.metric(
        "Macro flow regime",
        _regime_colored_label(macro["regime"]),
        f"Combined {macro['combined_total_cr']:+,.0f} Cr ({macro['days']}d)",
        delta_color="normal" if macro["combined_total_cr"] >= 0 else "inverse",
        border=True,
        height="stretch",
    )
    st.metric(
        "FII / FPI net flow",
        _signed_cr_colored(macro["fii_total_cr"]),
        f"Latest {macro['latest_fii_cr']:+,.0f} Cr ({macro['date_to'] or '—'})",
        delta_color="normal" if macro["latest_fii_cr"] >= 0 else "inverse",
        border=True,
        height="stretch",
    )
    st.metric(
        "DII net flow",
        _signed_cr_colored(macro["dii_total_cr"]),
        f"Latest {macro['latest_dii_cr']:+,.0f} Cr",
        delta_color="normal" if macro["latest_dii_cr"] >= 0 else "inverse",
        border=True,
        height="stretch",
    )
    st.metric(
        "Grade A+ / A setups",
        f":green[{high_conf_count}]",
        f"{trap_count} traps / churn filtered",
        delta_color="off",
        border=True,
        height="stretch",
    )

# Macro Guidance & Daily Flow Chart
if not flows_df.empty:
    m_col1, m_col2 = st.columns([1.3, 1.7], gap="medium")
    with m_col1:
        with st.container(border=True, height="stretch"):
            ui_utils.card_header(
                "Pre-market macro bias",
                f"Cash-market window: {macro['date_from']} to {macro['date_to']}",
            )
            if macro["regime"] == "Bullish tailwind":
                st.success(macro["guidance"], title="Bullish institutional tailwind", icon=":material/trending_up:")
            elif macro["regime"] == "Bearish headwind":
                st.error(macro["guidance"], title="Bearish institutional headwind", icon=":material/trending_down:")
            else:
                st.info(macro["guidance"], title=macro["regime"], icon=":material/info:")
            st.caption(
                f"Bulk/block deal dates: `{bundle['deal_date_from'] or '—'}` to `{bundle['deal_date_to'] or '—'}` · "
                f"FII DB: `{Path(fii_db_detected).name if fii_db_detected else 'Not connected'}`"
            )
    with m_col2:
        with st.container(border=True):
            ui_utils.card_header("Daily FII/FPI vs DII cash flows (₹ Cr)", "Net institutional participation by session")
            chart_flows = flows_df.copy()
            chart_flows["trade_date"] = chart_flows["trade_date"].astype(str)
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis", "valueFormatter": "₹%,.1f Cr"},
                    "grid": {"left": 56, "right": 18, "top": 34, "bottom": 28},
                    "dataset": {"source": chart_flows[["trade_date", "FII/FPI", "DII", "Combined Net"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "FII/FPI",
                            "itemStyle": {"color": "#16A34A"},
                            "encode": {"x": "trade_date", "y": "FII/FPI"},
                        },
                        {
                            "type": "bar",
                            "name": "DII",
                            "itemStyle": {"color": "#2563EB"},
                            "encode": {"x": "trade_date", "y": "DII"},
                        },
                        {
                            "type": "line",
                            "name": "Combined Net",
                            "itemStyle": {"color": "#F59E0B"},
                            "lineStyle": {"width": 2.5, "color": "#F59E0B"},
                            "encode": {"x": "trade_date", "y": "Combined Net"},
                            "smooth": False,
                        },
                    ],
                },
                height=210,
                alt=f"Daily FII and DII net cash flows from {macro['date_from']} to {macro['date_to']}, combined net ₹{macro['combined_total_cr']:+,.0f} Cr",
            )

# Filter Confluence Table
filtered = raw_conf.copy()
if not filtered.empty:
    if pool_choice:
        filtered = filtered[filtered["source_pool"].isin(pool_choice)]
    if direction_choice == "Long bias":
        filtered = filtered[filtered["direction"] == "Long bias"]
    elif direction_choice == "Short bias":
        filtered = filtered[filtered["direction"] == "Short bias"]
    elif direction_choice == "Traps / churn":
        filtered = filtered[filtered["setup_grade"] == "Avoid / Trap"]

    if hide_traps and direction_choice != "Traps / churn":
        filtered = filtered[filtered["setup_grade"] != "Avoid / Trap"]
    if min_mcap > 0 and direction_choice != "Traps / churn":
        filtered = filtered[filtered["market_cap_cr"].fillna(0) >= min_mcap]
    if min_score > 0 and direction_choice != "Traps / churn":
        filtered = filtered[filtered["confluence_score"] >= min_score]

filtered = filtered.reset_index(drop=True)

# Merge cached live 5-min technicals if available
tech_cache: dict[str, dict[str, Any]] = st.session_state.get("ic_tech_cache", {})
scan_n = int(str(scan_limit_label).split()[-1])

with st.container(border=True):
    tbl_ctrl = ui_utils.card_header(
        f"Unified intraday watchlist ({len(filtered)} candidates)",
        "Ranked by institutional flow + fundamental quality + deal VWAP proximity. Click 'Scan live 5m' to overlay color-coded 5-minute signals.",
        certified=True,
    )
    if tbl_ctrl.button(
        f"Scan live 5m ({scan_limit_label})",
        icon=":material/candlestick_chart:",
        type="primary",
        disabled=filtered.empty,
        help="Fetch 5-minute VWAP, 9/20 EMA, RSI(14), Volume Spike, and 15-min Opening Range from Yahoo Finance.",
    ):
        top_tickers = tuple(filtered["yf_ticker"].dropna().astype(str).head(scan_n).tolist())
        with st.spinner(f"Scanning live 5-minute candles for {len(top_tickers)} stocks..."):
            scanned = _cached_watchlist_scan(top_tickers)
        merged_cache = dict(tech_cache)
        merged_cache.update(scanned)
        st.session_state["ic_tech_cache"] = merged_cache
        tech_cache = merged_cache

    # Color key strip so user immediately understands table highlights
    st.markdown(
        ":green-badge[Green: Bullish / Sweet spot / Vol ≥ 1.5x] "
        ":orange-badge[Orange: Extended / Overbought / Caution] "
        ":red-badge[Red: Bearish / Negative / Trap] "
        ":blue-badge[Blue: Strong Setup / Active]"
    )

    if filtered.empty:
        st.info(
            "No stocks match your current filters. Try lowering the minimum confluence score or market cap threshold.",
            icon=":material/filter_list_off:",
        )
    else:
        display_df, _, _ = ui_utils.enrich_df_with_live_quotes(filtered, max_symbols=50)
        display_df = ui_utils.enrich_df_with_action_signals(display_df, max_symbols=50)
        display_df["bsh_badge"] = display_df["action_badge"]
        display_df["live_ltp"] = display_df["yf_ticker"].map(lambda t: tech_cache.get(t, {}).get("live_ltp"))
        display_df["live_vwap"] = display_df["yf_ticker"].map(lambda t: tech_cache.get(t, {}).get("vwap"))
        display_df["vs_live_vwap"] = display_df["yf_ticker"].map(lambda t: tech_cache.get(t, {}).get("vs_vwap_pct"))
        display_df["rsi14"] = display_df["yf_ticker"].map(lambda t: tech_cache.get(t, {}).get("rsi14"))
        display_df["vol_spike_x"] = display_df["yf_ticker"].map(lambda t: tech_cache.get(t, {}).get("vol_spike_x"))
        display_df["intraday_signal_raw"] = display_df["yf_ticker"].map(
            lambda t: tech_cache.get(t, {}).get("intraday_signal", "Not scanned")
        )
        # Wrap categorical statuses as 1-item lists for colored MultiselectColumn badges
        display_df["grade_badge"] = display_df["setup_grade"].map(lambda v: [str(v)] if pd.notna(v) else [])
        display_df["direction_badge"] = display_df["direction"].map(lambda v: [str(v)] if pd.notna(v) else [])
        display_df["signal_badge"] = display_df["intraday_signal_raw"].map(lambda v: [str(v)] if pd.notna(v) else [])
        display_df["open_report"] = display_df["company_key"].map(ui_utils.build_company_detail_url)
        display_df["chart_action"] = ":material/candlestick_chart: 5m"

        show_cols = [
            "open_report",
            "symbol",
            "company_name",
            "live_price",
            "price_change_pct",
            "price_trend",
            "bsh_badge",
            "grade_badge",
            "confluence_score",
            "direction_badge",
            "signal_badge",
            "inst_net_cr",
            "buy_vwap",
            "cmp_vs_buy_vwap_pct",
            "live_vwap",
            "rsi14",
            "vol_spike_x",
            "market_cap_cr",
            "roe",
            "net_profit_growth_yoy",
            "debt_to_equity",
            "risk_flags",
            "chart_action",
        ]

        styled_watchlist = (
            display_df[show_cols]
            .style.map(_style_signed_flow, subset=["inst_net_cr"])
            .map(_style_vs_deal_vwap, subset=["cmp_vs_buy_vwap_pct"])
            .map(_style_rsi, subset=["rsi14"])
            .map(_style_vol_spike, subset=["vol_spike_x"])
            .map(_style_quality_pct, subset=["roe", "net_profit_growth_yoy"])
        )
        styled_watchlist = ui_utils.apply_price_change_style(styled_watchlist, show_cols)

        st.dataframe(
            styled_watchlist,
            hide_index=True,
            height=420,
            column_config={
                "open_report": st.column_config.LinkColumn(
                    "Full",
                    display_text=":material/open_in_new:",
                    help="Open complete company report & 5-year price trend in a new browser window",
                    pinned=True,
                    width="small",
                ),
                "symbol": st.column_config.TextColumn("Symbol", pinned=True, width="small"),
                "company_name": st.column_config.TextColumn("Company", width="medium"),
                "live_price": st.column_config.NumberColumn("Live price (₹)", format="₹%,.2f"),
                "price_change_pct": st.column_config.NumberColumn("Change %", format="%+.2f%%"),
                "price_trend": st.column_config.TextColumn("Up / Down", width="small"),
                "bsh_badge": st.column_config.MultiselectColumn(
                    "Signal",
                    options=["BUY", "HOLD", "SELL"],
                    color=["green", "orange", "red"],
                    help="Technical indicator prediction (EMA20/DMA50/DMA200, RSI, MACD, Bollinger Bands, Volume)",
                    width="small",
                ),
                "grade_badge": st.column_config.MultiselectColumn(
                    "Grade",
                    options=GRADE_OPTIONS,
                    color=GRADE_COLORS,
                    width="medium",
                ),
                "confluence_score": st.column_config.ProgressColumn(
                    "Score",
                    min_value=0,
                    max_value=100,
                    format="%d",
                ),
                "direction_badge": st.column_config.MultiselectColumn(
                    "Bias",
                    options=DIRECTION_OPTIONS,
                    color=DIRECTION_COLORS,
                    width="small",
                ),
                "signal_badge": st.column_config.MultiselectColumn(
                    "5m Signal",
                    options=SIGNAL_OPTIONS,
                    color=SIGNAL_COLORS,
                    width="medium",
                ),
                "inst_net_cr": st.column_config.NumberColumn("Inst. Net", format="₹%.1f Cr"),
                "buy_vwap": st.column_config.NumberColumn("Deal VWAP", format="₹%.2f"),
                "cmp_vs_buy_vwap_pct": st.column_config.NumberColumn("vs Deal VWAP", format="%.1f%%"),
                "live_vwap": st.column_config.NumberColumn("5m VWAP", format="₹%.2f"),
                "rsi14": st.column_config.NumberColumn("5m RSI", format="%.1f"),
                "vol_spike_x": st.column_config.NumberColumn("Vol Spike", format="%.2fx"),
                "market_cap_cr": st.column_config.NumberColumn("Mkt Cap", format="₹%,.0f Cr"),
                "roe": st.column_config.NumberColumn("ROE", format="%.1f%%"),
                "net_profit_growth_yoy": st.column_config.NumberColumn("PAT Gr.", format="%.1f%%"),
                "debt_to_equity": st.column_config.NumberColumn("D/E", format="%.2fx"),
                "risk_flags": st.column_config.TextColumn("Risk / notes", width="medium"),
                "chart_action": st.column_config.ButtonColumn(
                    "5m chart",
                    key="ic_row_inspect",
                    type="secondary",
                ),
            },
            alt="Unified intraday watchlist combining FII and DII deal flows, company fundamentals, confluence scores, and color-coded live 5-minute signals",
        )

        click_state = st.session_state.get("ic_row_inspect")
        if click_state is not None:
            clicked_idx = int(click_state.row)
            if 0 <= clicked_idx < len(display_df):
                st.session_state["ic_selected_symbol"] = str(display_df.iloc[clicked_idx]["symbol"])

# Section 2: Interactive 5-Minute Intraday Chart & Position-Size Planner
if not filtered.empty:
    symbols_list = filtered["symbol"].tolist()
    sym_to_row = {str(r["symbol"]): r for r in filtered.to_dict(orient="records")}
    default_sym = st.session_state.get("ic_selected_symbol")
    if default_sym not in sym_to_row:
        default_sym = symbols_list[0]
        st.session_state["ic_selected_symbol"] = default_sym

    chart_col, risk_col = st.columns([2.1, 1.0], gap="medium")

    with chart_col:
        with st.container(border=True):
            ui_utils.card_header(
                "Live 5-minute chart & indicator check",
                "Blue = Price · Amber dashed = VWAP · Green = 9 EMA · Red = 20 EMA · Purple line = Inst. Deal VWAP",
            )
            sel_c1, sel_c2, sel_c3 = st.columns([2.6, 1.1, 1.1], vertical_alignment="bottom")
            chosen_sym = sel_c1.selectbox(
                "Select watchlist stock to inspect",
                options=symbols_list,
                index=symbols_list.index(default_sym),
                format_func=lambda s: f"{s} — {sym_to_row[s]['company_name']} ({sym_to_row[s]['setup_grade']})",
                key="ic_chart_select",
            )
            st.session_state["ic_selected_symbol"] = chosen_sym
            selected_meta = sym_to_row[chosen_sym]
            load_chart = sel_c2.button(
                "Load 5m chart",
                icon=":material/show_chart:",
                type="primary",
                width="stretch",
                key="ic_load_single_5m",
            )
            sel_c3.link_button(
                "Full & 5Y",
                url=ui_utils.build_company_detail_url(str(selected_meta["company_key"])),
                icon=":material/open_in_new:",
                type="secondary",
                width="stretch",
                help="Open complete company profile & 5-year price trend in a new browser window",
            )

            ticker_str = str(selected_meta["yf_ticker"])
            if load_chart:
                with st.spinner(f"Loading 5-minute bars for {ticker_str}..."):
                    bars_df, tech_sum = _cached_single_5m(ticker_str)
                st.session_state[f"ic_bars_{ticker_str}"] = (bars_df, tech_sum)
                updated_cache = dict(st.session_state.get("ic_tech_cache", {}))
                updated_cache[ticker_str] = tech_sum
                st.session_state["ic_tech_cache"] = updated_cache

            cached_pair = st.session_state.get(f"ic_bars_{ticker_str}")
            if cached_pair is None:
                st.info(
                    f"Click **Load 5m chart** to pull the latest 5-minute intraday candles for **{chosen_sym}** (`{ticker_str}`). "
                    f"Pre-market reference: Deal VWAP = `{ui_utils.fmt_num(selected_meta.get('buy_vwap'), prefix='₹')}` · "
                    f"DB CMP = `{ui_utils.fmt_num(selected_meta.get('current_price'), prefix='₹')}` · "
                    f"Clients: {selected_meta.get('top_clients') or '—'}",
                    icon=":material/candlestick_chart:",
                )
            else:
                bars_df, tech_sum = cached_pair
                if bars_df.empty:
                    st.warning(
                        f"Could not fetch 5-minute candles for `{ticker_str}` ({tech_sum.get('tech_status')}). "
                        "Verify internet connectivity or check the ticker directly in your broker terminal.",
                        title="Live 5-minute feed unavailable",
                        icon=":material/wifi_off:",
                    )
                else:
                    # Live color-coded indicator badge strip
                    _render_5m_indicator_badges(tech_sum, selected_meta)

                    sig_txt = str(tech_sum["intraday_signal"])
                    if "Bullish" in sig_txt:
                        sig_colored = f":green[{sig_txt}]"
                    elif "Bearish" in sig_txt:
                        sig_colored = f":red[{sig_txt}]"
                    elif "Overbought" in sig_txt or "Oversold" in sig_txt:
                        sig_colored = f":orange[{sig_txt}]"
                    else:
                        sig_colored = sig_txt

                    with st.grid(4, gap="small", row_height=96):
                        st.metric(
                            "5m Signal",
                            sig_colored,
                            f"{tech_sum['session_date']} {tech_sum['last_bar_ist']} IST",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )
                        st.metric(
                            "Live LTP vs VWAP",
                            f"₹{tech_sum['live_ltp']:,.2f}",
                            f"{tech_sum['vs_vwap_pct']:+.2f}% vs ₹{tech_sum['vwap']:,.2f}",
                            delta_color="normal" if tech_sum["vs_vwap_pct"] >= 0 else "inverse",
                            border=True,
                            height="stretch",
                        )
                        rsi_val = float(tech_sum["rsi14"])
                        rsi_colored = (
                            f":green[{rsi_val:.1f}]"
                            if 50.0 <= rsi_val <= 74.0
                            else (f":orange[{rsi_val:.1f}]" if rsi_val > 74.0 or rsi_val < 28.0 else f":red[{rsi_val:.1f}]")
                        )
                        st.metric(
                            "RSI (14) · Vol Spike",
                            rsi_colored,
                            f"{tech_sum['vol_spike_x']:.2f}x 20-bar avg",
                            delta_color="normal" if tech_sum["vol_spike_x"] >= 1.5 else "off",
                            border=True,
                            height="stretch",
                        )
                        st.metric(
                            "15m Opening Range",
                            f"₹{tech_sum['orh_15m']:,.2f}",
                            f"Low ₹{tech_sum['orl_15m']:,.2f}",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )

                    plot_df = bars_df[["time_label", "Close", "vwap", "ema9", "ema20", "Volume"]].copy()
                    plot_df["Close"] = plot_df["Close"].round(2)
                    plot_df["vwap"] = plot_df["vwap"].round(2)
                    plot_df["ema9"] = plot_df["ema9"].round(2)
                    plot_df["ema20"] = plot_df["ema20"].round(2)

                    mark_lines: list[dict[str, Any]] = [
                        {
                            "yAxis": tech_sum["orh_15m"],
                            "name": "15m ORH",
                            "lineStyle": {"color": "#16A34A", "type": "dotted", "width": 1.5},
                        },
                        {
                            "yAxis": tech_sum["orl_15m"],
                            "name": "15m ORL",
                            "lineStyle": {"color": "#DC2626", "type": "dotted", "width": 1.5},
                        },
                    ]
                    if selected_meta.get("buy_vwap"):
                        mark_lines.append(
                            {
                                "yAxis": float(selected_meta["buy_vwap"]),
                                "name": "Inst. Deal VWAP",
                                "lineStyle": {"color": "#8B5CF6", "type": "dashed", "width": 1.8},
                            }
                        )

                    st.echarts_chart(
                        {
                            "legend": {"top": 0},
                            "tooltip": {"trigger": "axis", "valueFormatter": "₹%,.2f"},
                            "grid": {"left": 60, "right": 56, "top": 34, "bottom": 48},
                            "dataset": {"source": plot_df},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "scale": True},
                            "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 4}],
                            "series": [
                                {
                                    "type": "line",
                                    "name": "Price (5m)",
                                    "showSymbol": False,
                                    "itemStyle": {"color": "#2563EB"},
                                    "lineStyle": {"width": 2.5, "color": "#2563EB"},
                                    "encode": {"x": "time_label", "y": "Close"},
                                    "markLine": {"silent": True, "symbol": "none", "data": mark_lines},
                                },
                                {
                                    "type": "line",
                                    "name": "Intraday VWAP",
                                    "showSymbol": False,
                                    "itemStyle": {"color": "#F59E0B"},
                                    "lineStyle": {"width": 2.2, "type": "dashed", "color": "#F59E0B"},
                                    "encode": {"x": "time_label", "y": "vwap"},
                                },
                                {
                                    "type": "line",
                                    "name": "9 EMA",
                                    "showSymbol": False,
                                    "itemStyle": {"color": "#10B981"},
                                    "lineStyle": {"width": 1.6, "color": "#10B981"},
                                    "encode": {"x": "time_label", "y": "ema9"},
                                },
                                {
                                    "type": "line",
                                    "name": "20 EMA",
                                    "showSymbol": False,
                                    "itemStyle": {"color": "#EF4444"},
                                    "lineStyle": {"width": 1.6, "color": "#EF4444"},
                                    "encode": {"x": "time_label", "y": "ema20"},
                                },
                            ],
                        },
                        height=300,
                        alt=f"5-minute intraday price, VWAP, 9 EMA, and 20 EMA chart for {chosen_sym} on {tech_sum['session_date']} showing {tech_sum['intraday_signal']}",
                    )

                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis", "valueFormatter": "compact"},
                            "grid": {"left": 60, "right": 56, "top": 12, "bottom": 24},
                            "dataset": {"source": plot_df[["time_label", "Volume"]]},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value"},
                            "series": [
                                {
                                    "type": "bar",
                                    "name": "Volume",
                                    "itemStyle": {"color": "#6366F1"},
                                    "encode": {"x": "time_label", "y": "Volume"},
                                }
                            ],
                        },
                        height=130,
                        alt=f"5-minute traded volume bars for {chosen_sym} on {tech_sum['session_date']}",
                    )

    with risk_col:
        with st.container(border=True):
            ui_utils.card_header(
                "Risk & position-size planner",
                f"Pre-filled for {chosen_sym} — never trade without a hard SL",
            )
            tech_ref = (st.session_state.get(f"ic_bars_{ticker_str}") or (None, {}))[1]
            default_entry = float(
                tech_ref.get("live_ltp")
                or selected_meta.get("current_price")
                or selected_meta.get("buy_vwap")
                or 100.0
            )
            is_short_bias = selected_meta.get("direction") == "Short bias"
            if is_short_bias:
                default_sl = float(tech_ref.get("swing_high_30m") or round(default_entry * 1.015, 2))
                if default_sl <= default_entry:
                    default_sl = round(default_entry * 1.015, 2)
            else:
                default_sl = float(tech_ref.get("swing_low_30m") or round(default_entry * 0.985, 2))
                if default_sl >= default_entry:
                    default_sl = round(default_entry * 0.985, 2)

            cap = st.number_input("Trading capital (₹)", min_value=1000.0, value=100000.0, step=10000.0, key="ic_cap")
            risk_pct = st.slider("Max risk per trade (%)", min_value=0.25, max_value=3.0, value=1.0, step=0.25, key="ic_risk_pct")
            r_c1, r_c2 = st.columns(2)
            entry_p = r_c1.number_input(
                "Planned entry (₹)",
                min_value=0.05,
                value=round(default_entry, 2),
                step=1.0,
                key=f"ic_entry_{chosen_sym}",
            )
            sl_p = r_c2.number_input(
                "Hard stop-loss (₹)",
                min_value=0.05,
                value=round(default_sl, 2),
                step=1.0,
                key=f"ic_sl_{chosen_sym}",
            )
            rr_choice = st.segmented_control(
                "Target Risk : Reward",
                ["1:1.5", "1:2", "1:3"],
                default="1:2",
                required=True,
                key="ic_rr",
            )
            rr_val = float(str(rr_choice).split(":")[1])

            plan = confluence.calculate_position_plan(cap, risk_pct, entry_p, sl_p, rr_val)
            if not plan.get("valid"):
                st.warning("Entry price and stop-loss must be different positive numbers.", icon=":material/warning:")
            else:
                side_badge = (
                    f":green-badge[LONG] **{chosen_sym}**"
                    if plan["side"] == "LONG"
                    else f":red-badge[SHORT] **{chosen_sym}**"
                )
                st.table(
                    {
                        "Trade side": side_badge,
                        "Suggested qty": f"**{plan['qty']:,} shares**",
                        "Hard stop-loss": f":red[**₹{plan['stop_loss']:,.2f}**] (risk ₹{plan['risk_per_share']:,.2f}/sh)",
                        "Target price": f":green[**₹{plan['target']:,.2f}**] ({rr_choice} R:R)",
                        "Max rupee risk": f":red[₹{plan['actual_risk']:,.2f}]",
                        "Potential reward": f":green[₹{plan['expected_reward']:,.2f}]",
                        "Capital deployed": f"₹{plan['position_value']:,.0f}",
                    },
                    border="horizontal",
                    alt=f"Position sizing and risk plan for {chosen_sym}",
                )
                st.caption("Educational calculator only—account for brokerage, STT, GST, and slippage.")

# Section 3: Secondary Intelligence (Pledge Alerts & Filtered Traps)
bottom_view = st.segmented_control(
    "Secondary signals",
    ["Promoter pledge alerts", "Filtered-out traps & HFT churn"],
    required=True,
    key="ic_bottom_tab",
)

if bottom_view == "Promoter pledge alerts":
    with st.container(border=True):
        ui_utils.card_header(
            "Recent promoter pledge & unpledge disclosures (MCap ≥ ₹1,000 Cr)",
            "Avoid longing fresh pledge creations or invocations; unpledges can support sentiment.",
        )
        if pledge_alerts_df.empty:
            st.info("No liquid promoter pledge/unpledge disclosures found in the connected window.", icon=":material/info:")
        else:
            pl_show, _, _ = ui_utils.enrich_df_with_live_quotes(pledge_alerts_df.head(30), max_symbols=30)
            pl_show = ui_utils.enrich_df_with_action_signals(pl_show, max_symbols=30)
            pl_show["bsh_badge"] = pl_show["action_badge"]
            pl_show["action_badge"] = pl_show["action_type"].map(lambda v: [str(v)] if pd.notna(v) else [])
            pl_cols = [
                "trans_date",
                "exchange",
                "nse_symbol",
                "company_name",
                "live_price",
                "price_change_pct",
                "price_trend",
                "bsh_badge",
                "action_badge",
                "disclosures",
                "total_pct_equity",
                "post_pledge_pct",
                "market_cap_cr",
                "pct_from_52w_high",
                "roe",
            ]
            styled_pl = ui_utils.style_price_change_cells(pl_show[pl_cols])
            st.dataframe(
                styled_pl,
                hide_index=True,
                height=300,
                column_config={
                    "trans_date": st.column_config.TextColumn("Date"),
                    "exchange": st.column_config.TextColumn("Exch"),
                    "nse_symbol": st.column_config.TextColumn("Symbol", pinned=True),
                    "company_name": st.column_config.TextColumn("Company"),
                    "live_price": st.column_config.NumberColumn("Live price (₹)", format="₹%,.2f"),
                    "price_change_pct": st.column_config.NumberColumn("Change %", format="%+.2f%%"),
                    "price_trend": st.column_config.TextColumn("Up / Down", width="small"),
                    "bsh_badge": st.column_config.MultiselectColumn(
                        "Signal",
                        options=["BUY", "HOLD", "SELL"],
                        color=["green", "orange", "red"],
                        help="Technical indicator prediction (EMA20/DMA50/DMA200, RSI, MACD, Bollinger Bands, Volume)",
                        width="small",
                    ),
                    "action_badge": st.column_config.MultiselectColumn(
                        "Action",
                        options=PLEDGE_ACTION_OPTIONS,
                        color=PLEDGE_ACTION_COLORS,
                    ),
                    "disclosures": st.column_config.NumberColumn("Filings", format="%d"),
                    "total_pct_equity": st.column_config.NumberColumn("Equity %", format="%.2f%%"),
                    "post_pledge_pct": st.column_config.NumberColumn("Post Pledge %", format="%.2f%%"),
                    "market_cap_cr": st.column_config.NumberColumn("Mkt Cap", format="₹%,.0f Cr"),
                    "pct_from_52w_high": st.column_config.NumberColumn("vs 52W Hi", format="%.1f%%"),
                    "roe": st.column_config.NumberColumn("ROE", format="%.1f%%"),
                },
                alt="Recent promoter pledge and unpledge disclosures with live prices, percentage change, up or down indicators, and color-coded actions",
            )
else:
    with st.container(border=True):
        ui_utils.card_header(
            "Filtered-out traps & prop/HFT churn",
            "High gross turnover dominated by HFT/prop desks or weak/loss-making fundamentals—common retail stop-loss traps.",
        )
        traps_df = raw_conf[raw_conf["setup_grade"] == "Avoid / Trap"].sort_values(
            "gross_value_cr", ascending=False
        )
        if traps_df.empty:
            st.info("No trap or churn stocks detected in the current dataset.", icon=":material/check_circle:")
        else:
            traps_enriched, _, _ = ui_utils.enrich_df_with_live_quotes(traps_df.head(30), max_symbols=30)
            traps_enriched = ui_utils.enrich_df_with_action_signals(traps_enriched, max_symbols=30)
            traps_enriched["bsh_badge"] = traps_enriched["action_badge"]
            traps_cols = [
                "symbol",
                "company_name",
                "live_price",
                "price_change_pct",
                "price_trend",
                "bsh_badge",
                "flow_bias",
                "gross_value_cr",
                "net_value_cr",
                "prop_share_pct",
                "market_cap_cr",
                "roe",
                "risk_flags",
                "top_clients",
            ]
            traps_show = traps_enriched[traps_cols]
            styled_traps = (
                traps_show.style.map(_style_signed_flow, subset=["net_value_cr"])
                .map(_style_quality_pct, subset=["roe"])
            )
            styled_traps = ui_utils.apply_price_change_style(styled_traps, traps_cols)
            st.dataframe(
                styled_traps,
                hide_index=True,
                height=300,
                column_config={
                    "symbol": st.column_config.TextColumn("Symbol", pinned=True),
                    "company_name": st.column_config.TextColumn("Company"),
                    "live_price": st.column_config.NumberColumn("Live price (₹)", format="₹%,.2f"),
                    "price_change_pct": st.column_config.NumberColumn("Change %", format="%+.2f%%"),
                    "price_trend": st.column_config.TextColumn("Up / Down", width="small"),
                    "bsh_badge": st.column_config.MultiselectColumn(
                        "Signal",
                        options=["BUY", "HOLD", "SELL"],
                        color=["green", "orange", "red"],
                        help="Technical indicator prediction (EMA20/DMA50/DMA200, RSI, MACD, Bollinger Bands, Volume)",
                        width="small",
                    ),
                    "flow_bias": st.column_config.TextColumn("Deal Bias"),
                    "gross_value_cr": st.column_config.NumberColumn("Gross Val", format="₹%,.1f Cr"),
                    "net_value_cr": st.column_config.NumberColumn("Net Val", format="₹%,.1f Cr"),
                    "prop_share_pct": st.column_config.NumberColumn("Prop/HFT %", format="%.1f%%"),
                    "market_cap_cr": st.column_config.NumberColumn("Mkt Cap", format="₹%,.0f Cr"),
                    "roe": st.column_config.NumberColumn("ROE", format="%.1f%%"),
                    "risk_flags": st.column_config.TextColumn("Why avoided"),
                    "top_clients": st.column_config.TextColumn("Top clients"),
                },
                alt="Stocks excluded from the watchlist with live price, percentage change, up or down indicator, and trap reasons",
            )
