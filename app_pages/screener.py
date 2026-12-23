"""Interactive stock screener covering all 12 NSE & BSE fundamental metrics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import ui_utils

FILTER_DEFAULTS: dict[str, object] = {
    "scr_preset": "All companies",
    "scr_search": "",
    "scr_exchange": "All exchanges",
    "scr_enriched_only": True,
    "scr_live_quotes": True,
    "scr_sectors": [],
    "scr_mcap_min": None,
    "scr_eps_min": None,
    "scr_rev_g_min": None,
    "scr_np_g_min": None,
    "scr_roe_min": None,
    "scr_roce_min": None,
    "scr_de_max": None,
    "scr_opm_min": None,
    "scr_pe_min": None,
    "scr_pe_max": None,
    "scr_pb_max": None,
    "scr_fcf_min": None,
    "scr_prom_min": None,
    "scr_pledge_max": None,
}

for k, v in FILTER_DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_screener_filters() -> None:
    """Reset all screener filters back to defaults."""
    for key, default_val in FILTER_DEFAULTS.items():
        st.session_state[key] = default_val


def _apply_min(df: pd.DataFrame, col: str, val: float | None) -> pd.DataFrame:
    if val is None:
        return df
    return df[df[col].notna() & (df[col] >= val)]


def _apply_max(df: pd.DataFrame, col: str, val: float | None) -> pd.DataFrame:
    if val is None:
        return df
    return df[df[col].notna() & (df[col] <= val)]


# Header
with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("NSE & BSE fundamentals screener", icon=":material/filter_alt:", anchor=False)
        st.caption(
            "Multi-source equity fundamentals combining NSE India, BSE India, Screener.in, and Yahoo Finance."
        )
    actions_box = st.container(horizontal=True, horizontal_alignment="right", width="content")
    if actions_box.button("Metric guide", icon=":material/menu_book:", type="tertiary"):
        ui_utils.metric_definitions_drawer()
    actions_box.button(
        "Reset filters",
        icon=":material/restart_alt:",
        type="tertiary",
        on_click=reset_screener_filters,
    )

raw_df = ui_utils.cached_companies_df()
stats = ui_utils.cached_sync_stats()

# Preset bar bound to URL query params
preset = st.pills(
    "Quick screens",
    ui_utils.PRESET_SCREENS,
    selection_mode="single",
    key="scr_preset",
    bind="query-params",
)
if not preset:
    preset = "All companies"

# Sidebar filters
with st.sidebar:
    st.subheader("Screener filters", anchor=False)
    search_q = st.text_input(
        "Search company, symbol, or ISIN",
        placeholder="e.g. TCS, 500325, Reliance",
        key="scr_search",
    )
    exchange_choice = st.segmented_control(
        "Exchange universe",
        ["All exchanges", "NSE & BSE", "NSE only", "BSE only", "NIFTY 500"],
        required=True,
        key="scr_exchange",
    )
    enriched_only = st.toggle(
        "Only enriched companies",
        key="scr_enriched_only",
        help="Hide companies queued for enrichment so every displayed row has fundamental ratios.",
    )

    available_sectors = sorted(
        [s for s in raw_df["sector"].dropna().unique().tolist() if str(s).strip()]
    )
    selected_sectors = st.multiselect(
        "Sector",
        options=available_sectors,
        key="scr_sectors",
    )

    st.divider()
    st.markdown("**Fundamental thresholds**")
    st.caption("Leave blank to skip a constraint.")

    c1, c2 = st.columns(2)
    mcap_min = c1.number_input("Min mkt cap (₹ Cr)", value=None, step=500.0, placeholder="Any", key="scr_mcap_min")
    eps_min = c2.number_input("Min EPS (₹)", value=None, step=5.0, placeholder="Any", key="scr_eps_min")

    rev_g_min = c1.number_input("Min rev growth (%)", value=None, step=2.0, placeholder="Any", key="scr_rev_g_min")
    np_g_min = c2.number_input("Min profit growth (%)", value=None, step=2.0, placeholder="Any", key="scr_np_g_min")

    roe_min = c1.number_input("Min ROE (%)", value=None, step=2.0, placeholder="Any", key="scr_roe_min")
    roce_min = c2.number_input("Min ROCE (%)", value=None, step=2.0, placeholder="Any", key="scr_roce_min")

    de_max = c1.number_input("Max debt / equity", value=None, min_value=0.0, step=0.1, placeholder="Any", key="scr_de_max")
    opm_min = c2.number_input("Min OPM (%)", value=None, step=2.0, placeholder="Any", key="scr_opm_min")

    pe_min = c1.number_input("Min P/E ratio", value=None, min_value=0.0, step=1.0, placeholder="Any", key="scr_pe_min")
    pe_max = c2.number_input("Max P/E ratio", value=None, min_value=0.0, step=2.0, placeholder="Any", key="scr_pe_max")

    pb_max = c1.number_input("Max P/B ratio", value=None, min_value=0.0, step=0.5, placeholder="Any", key="scr_pb_max")
    fcf_min = c2.number_input("Min FCF (₹ Cr)", value=None, step=100.0, placeholder="Any", key="scr_fcf_min")

    prom_min = c1.number_input("Min promoter (%)", value=None, min_value=0.0, max_value=100.0, step=5.0, placeholder="Any", key="scr_prom_min")
    pledge_max = c2.number_input("Max pledge (%)", value=None, min_value=0.0, max_value=100.0, step=1.0, placeholder="Any", key="scr_pledge_max")

# Apply filtering
df = raw_df.copy()
if enriched_only:
    df = df[df["sync_status"] == "synced"]

df = ui_utils.apply_preset_filter(df, preset)

if exchange_choice == "NSE & BSE":
    df = df[df["exchanges"] == "NSE & BSE"]
elif exchange_choice == "NSE only":
    df = df[df["nse_symbol"].notna() & (df["nse_symbol"] != "")]
elif exchange_choice == "BSE only":
    df = df[df["bse_code"].notna() & (df["bse_code"] != "")]
elif exchange_choice == "NIFTY 500":
    df = df[df["nifty500"] == 1]

if selected_sectors:
    df = df[df["sector"].isin(selected_sectors)]

if search_q and search_q.strip():
    q = search_q.strip().lower()
    mask = (
        df["company_name"].fillna("").str.lower().str.contains(q, regex=False)
        | df["nse_symbol"].fillna("").str.lower().str.contains(q, regex=False)
        | df["bse_code"].fillna("").str.lower().str.contains(q, regex=False)
        | df["isin"].fillna("").str.lower().str.contains(q, regex=False)
    )
    df = df[mask]

df = _apply_min(df, "market_cap_cr", mcap_min)
df = _apply_min(df, "eps", eps_min)
df = _apply_min(df, "revenue_growth_yoy", rev_g_min)
df = _apply_min(df, "net_profit_growth_yoy", np_g_min)
df = _apply_min(df, "roe", roe_min)
df = _apply_min(df, "roce", roce_min)
df = _apply_max(df, "debt_to_equity", de_max)
df = _apply_min(df, "opm_pct", opm_min)
df = _apply_min(df, "pe_ratio", pe_min)
df = _apply_max(df, "pe_ratio", pe_max)
df = _apply_max(df, "pb_ratio", pb_max)
df = _apply_min(df, "free_cash_flow_cr", fcf_min)
df = _apply_min(df, "promoter_holding_pct", prom_min)
df = _apply_max(df, "promoter_pledge_pct", pledge_max)

# KPI Row
with st.grid(4, gap="medium", row_height=120):
    st.metric(
        "NSE & BSE universe",
        f"{stats['total']:,}",
        f"{stats['nse_count']:,} NSE · {stats['bse_count']:,} BSE",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Enriched fundamentals",
        f"{stats['synced_count']:,}",
        f"{(stats['synced_count'] / max(1, stats['total'])) * 100:.1f}% of listed universe",
        delta_color="off",
        border=True,
        height="stretch",
    )
    med_roce = df["roce"].median() if not df.empty and df["roce"].notna().any() else None
    med_pe = df["pe_ratio"].median() if not df.empty and df["pe_ratio"].notna().any() else None
    st.metric(
        "Matching companies",
        f"{len(df):,}",
        f"Median ROCE {ui_utils.fmt_num(med_roce, '%', decimals=1)} · P/E {ui_utils.fmt_num(med_pe, 'x', decimals=1)}",
        delta_color="off",
        border=True,
        height="stretch",
    )
    pledge_alerts = int((df["promoter_pledge_pct"].fillna(0) >= 15).sum()) if not df.empty else 0
    st.metric(
        "High pledge alerts (>=15%)",
        f"{pledge_alerts:,}",
        "0 high-pledge matches" if pledge_alerts == 0 else "Elevated leverage flag",
        delta_color="off",
        border=True,
        height="stretch",
    )

# Main Screener Table
with st.container(border=True):
    live_enabled = bool(st.session_state.get("scr_live_quotes", True))
    live_count = 0
    fetched_at = ""
    table_source_df = df

    if not df.empty and live_enabled:
        table_source_df, live_count, fetched_at = ui_utils.enrich_df_with_live_quotes(
            df, max_symbols=50
        )
        table_source_df = ui_utils.enrich_df_with_action_signals(table_source_df, max_symbols=50)

    base_caption = f"Showing {len(df):,} companies. Click Open (↗) on any row for the full 5Y trend report, or Inspect for a quick drawer."
    if live_enabled and not df.empty:
        if live_count > 0:
            base_caption += f" Live quotes updated {fetched_at} ({live_count} of {min(len(df), 50)} top-mcap rows; others show synced price)."
        else:
            base_caption += " Live quotes unavailable right now; showing last synced prices."

    tbl_ctrl = ui_utils.card_header(
        "Screened equities",
        base_caption,
        certified=True,
    )
    tbl_ctrl.toggle(
        "Live quotes",
        key="scr_live_quotes",
        help="Fetch latest prices, % change, and up/down indicators from Yahoo Finance (top 50 by market cap, cached 60s).",
    )
    if tbl_ctrl.button(
        "Refresh quotes",
        icon=":material/refresh:",
        type="tertiary",
        width="content",
        disabled=not live_enabled,
    ):
        ui_utils.cached_live_quotes.clear()
        st.rerun()
    csv_bytes = table_source_df.drop(columns=["sync_error"], errors="ignore").to_csv(index=False).encode("utf-8")
    tbl_ctrl.download_button(
        "Export CSV",
        data=csv_bytes,
        file_name="nse_bse_screener_filtered.csv",
        mime="text/csv",
        icon=":material/download:",
        type="secondary",
        width="content",
    )

    if df.empty:
        st.info("No companies match the current filters. Try relaxing thresholds or toggling 'Only enriched companies'.", icon=":material/info:")
    else:
        display_df = table_source_df.reset_index(drop=True).copy()
        if "live_price" not in display_df.columns:
            display_df["live_price"] = display_df["current_price"]
        if "price_change_pct" not in display_df.columns:
            display_df["price_change_pct"] = pd.Series([None] * len(display_df), dtype="float64")
        if "price_trend" not in display_df.columns:
            display_df["price_trend"] = "—"
        if "action_badge" not in display_df.columns:
            display_df["action_badge"] = [["HOLD"] for _ in range(len(display_df))]
        display_df.insert(0, "open_report", display_df["company_key"].map(ui_utils.build_company_detail_url))
        display_df.insert(1, "inspect", ":material/visibility: Quick")

        cols_to_show = [
            "open_report",
            "inspect",
            "company_name",
            "nse_symbol",
            "market_cap_cr",
            "live_price",
            "price_change_pct",
            "price_trend",
            "action_badge",
            "bse_code",
            "exchanges",
            "sector",
            "eps",
            "revenue_growth_yoy",
            "net_profit_growth_yoy",
            "roe",
            "roce",
            "debt_to_equity",
            "opm_pct",
            "pe_ratio",
            "pb_ratio",
            "free_cash_flow_cr",
            "promoter_holding_pct",
            "promoter_pledge_pct",
            "data_sources",
        ]
        table_view = display_df[cols_to_show]
        styled_table = ui_utils.style_price_change_cells(table_view)

        def _handle_inspect_click() -> None:
            pass

        st.dataframe(
            styled_table,
            height=480,
            hide_index=True,
            key="screener_main_df",
            alt="Filtered NSE and BSE listed companies with live price, percentage change, up or down indicator, 12 financial metrics, and full report links",
            column_config={
                "open_report": st.column_config.LinkColumn(
                    "Full",
                    display_text=":material/open_in_new:",
                    help="Open complete company report & 5-year price trend in a new browser tab/window",
                    pinned=True,
                    width="small",
                ),
                "inspect": st.column_config.ButtonColumn(
                    "Quick",
                    key="screener_inspect_btn",
                    type="tertiary",
                    pinned=True,
                    on_click=_handle_inspect_click,
                ),
                "company_name": st.column_config.TextColumn("Company", pinned=True, width="medium"),
                "nse_symbol": st.column_config.TextColumn("NSE", pinned=True, width="small"),
                "bse_code": st.column_config.TextColumn("BSE", width="small"),
                "exchanges": st.column_config.TextColumn("Exchange", width="small"),
                "sector": st.column_config.TextColumn("Sector", width="medium"),
                "market_cap_cr": st.column_config.NumberColumn("Mkt cap (₹ Cr)", format="%,.0f"),
                "live_price": st.column_config.NumberColumn("Live price (₹)", format="₹%,.2f"),
                "price_change_pct": st.column_config.NumberColumn("Change %", format="%+.2f%%"),
                "price_trend": st.column_config.TextColumn("Up / Down", width="small"),
                "action_badge": st.column_config.MultiselectColumn(
                    "Signal",
                    options=["BUY", "HOLD", "SELL"],
                    color=["green", "orange", "red"],
                    help="Technical indicator prediction (EMA20/DMA50/DMA200, RSI, MACD, Bollinger Bands, Volume)",
                    width="small",
                ),
                "eps": st.column_config.NumberColumn("EPS (₹)", format="₹%.2f"),
                "revenue_growth_yoy": st.column_config.NumberColumn("Rev growth %", format="%.1f%%"),
                "net_profit_growth_yoy": st.column_config.NumberColumn("Profit growth %", format="%.1f%%"),
                "roe": st.column_config.NumberColumn("ROE %", format="%.1f%%"),
                "roce": st.column_config.NumberColumn("ROCE %", format="%.1f%%"),
                "debt_to_equity": st.column_config.NumberColumn("D/E (x)", format="%.2f"),
                "opm_pct": st.column_config.NumberColumn("OPM %", format="%.1f%%"),
                "pe_ratio": st.column_config.NumberColumn("P/E", format="%.1f"),
                "pb_ratio": st.column_config.NumberColumn("P/B", format="%.2f"),
                "free_cash_flow_cr": st.column_config.NumberColumn("FCF (₹ Cr)", format="%,.0f"),
                "promoter_holding_pct": st.column_config.NumberColumn("Promoter %", format="%.1f%%"),
                "promoter_pledge_pct": st.column_config.NumberColumn("Pledge %", format="%.2f%%"),
                "data_sources": st.column_config.TextColumn("Sources", width="medium"),
            },
        )

        click_state = st.session_state.get("screener_inspect_btn")
        if click_state is not None:
            row_idx = click_state["row"]
            if 0 <= row_idx < len(display_df):
                ui_utils.company_snapshot_drawer(display_df.iloc[row_idx].to_dict())

# Visual Analytics Row (ECharts with dataset.source)
chart_df = df[df["sync_status"] == "synced"].copy() if not df.empty else pd.DataFrame()
if not chart_df.empty:
    col_l, col_r = st.columns(2)

    with col_l:
        with st.container(border=True):
            ui_utils.card_header(
                "Valuation vs capital efficiency",
                "Filtered companies with 0 < P/E <= 100 and -20% <= ROCE <= 100%",
            )
            scatter_df = chart_df[
                chart_df["pe_ratio"].between(0.1, 100.0)
                & chart_df["roce"].between(-20.0, 100.0)
            ][["company_name", "pe_ratio", "roce", "roe", "market_cap_cr"]].dropna(
                subset=["pe_ratio", "roce"]
            )
            if scatter_df.empty:
                st.caption("No companies fall inside the scatter bounds for the current filter.")
            else:
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "item"},
                        "grid": {"left": 55, "right": 25, "top": 25, "bottom": 45},
                        "dataset": {"source": scatter_df},
                        "xAxis": {"type": "value", "name": "P/E ratio", "nameLocation": "middle", "nameGap": 28},
                        "yAxis": {"type": "value", "name": "ROCE (%)"},
                        "series": [
                            {
                                "type": "scatter",
                                "symbolSize": 10,
                                "encode": {
                                    "x": "pe_ratio",
                                    "y": "roce",
                                    "tooltip": ["company_name", "pe_ratio", "roce", "roe", "market_cap_cr"],
                                },
                            }
                        ],
                    },
                    height=340,
                    key="screener_pe_roce_scatter",
                    alt="Scatter plot of P/E ratio versus ROCE percentage across filtered companies",
                )

    with col_r:
        with st.container(border=True):
            ui_utils.card_header(
                "Median ROCE by sector",
                "Top sectors in current filtered view",
            )
            sec_agg = (
                chart_df.dropna(subset=["sector", "roce"])
                .groupby("sector", as_index=False)["roce"]
                .median()
                .sort_values("roce", ascending=True)
                .tail(12)
            )
            if sec_agg.empty:
                st.caption("No sector breakdown available for the current selection.")
            else:
                sec_agg["roce"] = sec_agg["roce"].round(2)
                bar_h = max(280, 60 + 24 * len(sec_agg))
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 170, "right": 30, "top": 15, "bottom": 35},
                        "dataset": {"source": sec_agg},
                        "xAxis": {"type": "value", "name": "Median ROCE (%)"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "roce", "y": "sector"},
                            }
                        ],
                    },
                    height=bar_h,
                    key="screener_sector_roce_bar",
                    alt="Horizontal bar chart showing median ROCE percentage across top sectors",
                )
