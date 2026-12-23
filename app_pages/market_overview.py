"""Sector benchmarks, capital efficiency leaders, and promoter pledge risk monitor."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import ui_utils

with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("Sector & pledge risk insights", icon=":material/pie_chart:", anchor=False)
        st.caption("Sector-level valuation & return medians, free cash flow leaders, and promoter pledging exposure.")

df = ui_utils.cached_companies_df()
enriched = df[df["sync_status"] == "synced"].copy() if not df.empty else pd.DataFrame()

if enriched.empty:
    st.info("No enriched companies yet. Run a sync batch on Data sync & coverage first.", icon=":material/info:")
    st.stop()

with st.grid(4, gap="medium", row_height=120):
    st.metric(
        "Enriched market cap",
        ui_utils.fmt_cr(enriched["market_cap_cr"].sum()),
        f"{len(enriched):,} synced companies",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Median P/E · P/B",
        f"{ui_utils.fmt_num(enriched['pe_ratio'].median(), 'x', decimals=1)} · {ui_utils.fmt_num(enriched['pb_ratio'].median(), 'x', decimals=2)}",
        "Across enriched universe",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Median ROE · ROCE",
        f"{ui_utils.fmt_num(enriched['roe'].median(), '%', decimals=1)} · {ui_utils.fmt_num(enriched['roce'].median(), '%', decimals=1)}",
        f"Median OPM {ui_utils.fmt_num(enriched['opm_pct'].median(), '%', decimals=1)}",
        delta_color="off",
        border=True,
        height="stretch",
    )
    pledged_cnt = int((df["promoter_pledge_pct"].fillna(0) > 0).sum())
    high_pledge_cnt = int((df["promoter_pledge_pct"].fillna(0) >= 15).sum())
    st.metric(
        "Promoter pledge exposure",
        f"{pledged_cnt:,} with >0% pledge",
        f"{high_pledge_cnt:,} with >=15% pledged",
        delta_color="off",
        border=True,
        height="stretch",
    )

# Sector aggregation
sec_df = (
    enriched.dropna(subset=["sector"])
    .groupby("sector", as_index=False)
    .agg(
        companies=("company_key", "count"),
        total_mcap_cr=("market_cap_cr", "sum"),
        median_pe=("pe_ratio", "median"),
        median_pb=("pb_ratio", "median"),
        median_roe=("roe", "median"),
        median_roce=("roce", "median"),
        median_opm=("opm_pct", "median"),
        median_de=("debt_to_equity", "median"),
        median_rev_growth=("revenue_growth_yoy", "median"),
        total_fcf_cr=("free_cash_flow_cr", "sum"),
        avg_promoter_pct=("promoter_holding_pct", "mean"),
    )
    .sort_values("total_mcap_cr", ascending=False)
)

with st.container(border=True):
    ui_utils.card_header(
        "Sector fundamentals benchmark",
        "Medians across synced NSE & BSE companies grouped by sector",
        certified=True,
    )
    st.dataframe(
        sec_df,
        height=360,
        hide_index=True,
        alt="Sector-level median PE, PB, ROE, ROCE, OPM, debt to equity, and total free cash flow",
        column_config={
            "sector": st.column_config.TextColumn("Sector", pinned=True),
            "companies": st.column_config.NumberColumn("Companies", format="%d"),
            "total_mcap_cr": st.column_config.NumberColumn("Total mkt cap (₹ Cr)", format="%,.0f"),
            "median_pe": st.column_config.NumberColumn("Med P/E", format="%.1f"),
            "median_pb": st.column_config.NumberColumn("Med P/B", format="%.2f"),
            "median_roe": st.column_config.NumberColumn("Med ROE %", format="%.1f%%"),
            "median_roce": st.column_config.NumberColumn("Med ROCE %", format="%.1f%%"),
            "median_opm": st.column_config.NumberColumn("Med OPM %", format="%.1f%%"),
            "median_de": st.column_config.NumberColumn("Med D/E", format="%.2f"),
            "median_rev_growth": st.column_config.NumberColumn("Med rev growth %", format="%.1f%%"),
            "total_fcf_cr": st.column_config.NumberColumn("Total FCF (₹ Cr)", format="%,.0f"),
            "avg_promoter_pct": st.column_config.NumberColumn("Avg promoter %", format="%.1f%%"),
        },
    )

col_a, col_b = st.columns(2)

with col_a:
    with st.container(border=True):
        ui_utils.card_header(
            "Sector profitability vs valuation",
            "Top 10 sectors by market cap comparing median ROE (%) and median P/E",
        )
        top_sec = sec_df.head(10).copy()
        for col in ["median_roe", "median_roce", "median_pe"]:
            top_sec[col] = top_sec[col].round(2)
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 50, "right": 20, "top": 40, "bottom": 85},
                "dataset": {"source": top_sec[["sector", "median_roe", "median_roce", "median_pe"]]},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 30}},
                "yAxis": {"type": "value"},
                "series": [
                    {"type": "bar", "name": "Median ROE %", "encode": {"x": "sector", "y": "median_roe"}},
                    {"type": "bar", "name": "Median ROCE %", "encode": {"x": "sector", "y": "median_roce"}},
                    {"type": "line", "name": "Median P/E", "encode": {"x": "sector", "y": "median_pe"}},
                ],
            },
            height=360,
            key="mo_sector_roe_pe",
            alt="Top 10 sectors comparing median ROE, ROCE, and P/E ratio",
        )

with col_b:
    with st.container(border=True):
        ui_utils.card_header(
            "Highest promoter pledging across NSE & BSE",
            "Companies with highest % of promoter shares pledged (from NSE SAST/SHP bulk disclosures)",
        )
        pledge_df = (
            df[df["promoter_pledge_pct"].fillna(0) > 0]
            .sort_values("promoter_pledge_pct", ascending=False)
            .head(20)
            .copy()
        )
        if pledge_df.empty:
            st.caption("No companies with positive promoter pledging found in current dataset.")
        else:
            chart_pl = pledge_df.head(12).sort_values("promoter_pledge_pct", ascending=True).copy()
            chart_pl["label"] = chart_pl["nse_symbol"].fillna(chart_pl["bse_code"]).fillna(chart_pl["company_name"])
            bar_h = max(280, 60 + 24 * len(chart_pl))
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 115, "right": 30, "top": 15, "bottom": 35},
                    "dataset": {"source": chart_pl[["label", "promoter_pledge_pct", "company_name"]]},
                    "xAxis": {"type": "value", "max": 100, "name": "Pledged % of promoter shares"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "promoter_pledge_pct", "y": "label"},
                        }
                    ],
                },
                height=bar_h,
                key="mo_pledge_top",
                alt="Horizontal bar chart of companies with highest promoter share pledging percentages",
            )

with st.container(border=True):
    watchlist_raw = (
        df[df["promoter_pledge_pct"].fillna(0) > 0]
        .sort_values(["promoter_pledge_pct", "market_cap_cr"], ascending=[False, False])
        .head(100)
    )
    wl_live_cnt = 0
    wl_fetched_at = ""
    if not watchlist_raw.empty:
        watchlist_enriched, wl_live_cnt, wl_fetched_at = ui_utils.enrich_df_with_live_quotes(
            watchlist_raw, max_symbols=50
        )
        watchlist_enriched = ui_utils.enrich_df_with_action_signals(watchlist_enriched, max_symbols=50)
        watchlist = watchlist_enriched[
            [
                "company_name",
                "nse_symbol",
                "bse_code",
                "market_cap_cr",
                "live_price",
                "price_change_pct",
                "price_trend",
                "action_badge",
                "promoter_holding_pct",
                "promoter_pledge_pct",
                "promoter_pledge_total_pct",
                "debt_to_equity",
                "roe",
                "pe_ratio",
            ]
        ]
    else:
        watchlist = pd.DataFrame()

    wl_caption = "Includes bulk NSE pledge filings across the full 5,300+ universe even before deep enrichment."
    if wl_live_cnt > 0:
        wl_caption += f" Live quotes updated {wl_fetched_at} ({wl_live_cnt} of {min(len(watchlist), 50)} top-mcap rows)."

    ui_utils.card_header(
        "Promoter pledge watchlist (all disclosed > 0%)",
        wl_caption,
    )
    if watchlist.empty:
        st.caption("No pledged companies found.")
    else:
        styled_wl = ui_utils.style_price_change_cells(watchlist)
        st.dataframe(
            styled_wl,
            height=340,
            hide_index=True,
            alt="Watchlist of NSE and BSE companies with positive promoter pledging, live price, percentage change, and up or down indicator",
            column_config={
                "company_name": st.column_config.TextColumn("Company", pinned=True),
                "nse_symbol": st.column_config.TextColumn("NSE"),
                "bse_code": st.column_config.TextColumn("BSE"),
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
                "promoter_holding_pct": st.column_config.NumberColumn("Promoter %", format="%.2f%%"),
                "promoter_pledge_pct": st.column_config.NumberColumn("Promoter pledged %", format="%.2f%%"),
                "promoter_pledge_total_pct": st.column_config.NumberColumn("Total shares pledged %", format="%.2f%%"),
                "debt_to_equity": st.column_config.NumberColumn("D/E", format="%.2f"),
                "roe": st.column_config.NumberColumn("ROE %", format="%.1f%%"),
                "pe_ratio": st.column_config.NumberColumn("P/E", format="%.1f"),
            },
        )
