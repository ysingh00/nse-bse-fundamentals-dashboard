"""Company deep-dive view with 12-metric scorecard and historical ECharts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import pipeline
import ui_utils

df = ui_utils.cached_companies_df()

with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("Company deep dive", icon=":material/monitoring:", anchor=False)
        st.caption("Inspect all 12 fundamentals, exchange metadata, shareholding, and multi-year trends.")

if df.empty:
    st.info("No companies in the database yet. Open Data sync & coverage to fetch the NSE & BSE universe.", icon=":material/info:")
    st.stop()

# Build readable labels prioritizing enriched companies first
df_labels = df.copy()
df_labels["display_label"] = df_labels.apply(
    lambda r: (
        f"{r['company_name']} "
        f"({r['nse_symbol'] or r['bse_code'] or r['company_key']})"
        f"{'' if r['sync_status'] == 'synced' else ' [pending enrichment]'}"
    ),
    axis=1,
)
keys = df_labels["company_key"].tolist()
labels_map = dict(zip(keys, df_labels["display_label"]))

# Resolve target company from URL query param (?company=...) first, then session state.
url_company = str(st.query_params.get("company") or "").strip()
resolved_url_key: str | None = None
if url_company:
    if url_company in keys:
        resolved_url_key = url_company
    else:
        url_upper = url_company.upper()
        match_df = df_labels[
            (df_labels["nse_symbol"].fillna("").str.upper() == url_upper)
            | (df_labels["bse_code"].fillna("").astype(str).str.strip() == url_company)
            | (df_labels["isin"].fillna("").str.upper() == url_upper)
        ]
        if not match_df.empty:
            resolved_url_key = str(match_df["company_key"].iloc[0])

# Track last applied URL param so clicking a new Full link always switches companies,
# while changing the selectbox manually keeps working normally.
if resolved_url_key and st.session_state.get("_cd_last_url_company") != resolved_url_key:
    st.session_state["company"] = resolved_url_key
    st.session_state["selected_company_key"] = resolved_url_key
    st.session_state["_cd_last_url_company"] = resolved_url_key
elif "company" not in st.session_state:
    preselected = st.session_state.get("selected_company_key")
    if preselected in keys:
        st.session_state["company"] = preselected
    else:
        st.session_state["company"] = keys[0]

def _sync_company_query_param() -> None:
    chosen = st.session_state.get("company")
    if chosen in keys:
        st.session_state["selected_company_key"] = chosen
        st.session_state["_cd_last_url_company"] = chosen
        st.query_params["company"] = chosen

ctrl_c1, ctrl_c2 = st.columns([4, 1], vertical_alignment="bottom")
selected_key = ctrl_c1.selectbox(
    "Select NSE or BSE listed company",
    options=keys,
    format_func=lambda k: labels_map.get(k, k),
    key="company",
    on_change=_sync_company_query_param,
)
st.session_state["selected_company_key"] = selected_key
if st.query_params.get("company") != selected_key:
    st.query_params["company"] = selected_key
    st.session_state["_cd_last_url_company"] = selected_key

row = df[df["company_key"] == selected_key].iloc[0].to_dict()

if ctrl_c2.button(
    "Refresh live",
    icon=":material/refresh:",
    type="primary",
    width="stretch",
    help="Fetch latest NSE, BSE, and Screener.in fundamentals for this company",
):
    with st.spinner(f"Fetching live data for {row.get('company_name')}..."):
        ok, msg = pipeline.enrich_single_company(
            row,
            pipeline.RateLimiter(0.3),
            pipeline.RateLimiter(0.2),
        )
        st.cache_data.clear()
    if ok:
        st.success(msg, icon=":material/check_circle:")
        st.rerun()
    else:
        st.error(msg, icon=":material/error:")

# Identity & provenance card
with st.container(border=True):
    st.subheader(row.get("company_name") or "Company", anchor=False)
    st.markdown(
        f"**Exchanges:** {row.get('exchanges') or '—'} · "
        f"**NSE:** `{row.get('nse_symbol') or '—'}` · "
        f"**BSE:** `{row.get('bse_code') or '—'}` · "
        f"**ISIN:** `{row.get('isin') or '—'}`"
    )
    st.caption(
        f"Sector: {row.get('sector') or '—'} · "
        f"Industry: {row.get('industry') or '—'} · "
        f"Sources: {row.get('data_sources') or '—'} · "
        f"Last synced: {row.get('last_synced_at') or 'Pending'}"
    )

if row.get("sync_status") != "synced":
    st.warning(
        "This company's deep fundamentals have not been synced yet. Click 'Refresh live' above to pull NSE, BSE, and Screener.in metrics immediately.",
        icon=":material/pending:",
    )

# 5-Year Daily Price Trend & Moving Averages
with st.container(border=True):
    ui_utils.render_5y_price_trend_section(row, compact=False, key_prefix="cd")

# 12+ Metrics Grid
cd_yf_tk = ui_utils.build_yf_ticker(row.get("nse_symbol"), row.get("bse_code"))
cd_quotes, cd_fetched_at = ui_utils.cached_live_quotes((cd_yf_tk,)) if cd_yf_tk else ({}, "")
cd_q = cd_quotes.get(cd_yf_tk) if cd_yf_tk else None
cd_sig = ui_utils.cached_batch_signals((cd_yf_tk,)).get(cd_yf_tk) if cd_yf_tk else None
if cd_sig:
    cd_act = str(cd_sig["action"])
    cd_sc = int(cd_sig["score"])
    if cd_act == "BUY":
        st.markdown(f":green-badge[:material/trending_up: Signal: BUY ({cd_sc}/100)] *Educational technical indicator only*")
    elif cd_act == "SELL":
        st.markdown(f":red-badge[:material/trending_down: Signal: SELL ({cd_sc}/100)] *Educational technical indicator only*")
    else:
        st.markdown(f":orange-badge[:material/swap_horiz: Signal: HOLD ({cd_sc}/100)] *Educational technical indicator only*")
cd_price_val = cd_q["price"] if cd_q else row.get("current_price")
cd_delta: float | str | None = None
cd_delta_desc: str | None = None
if cd_q is not None:
    if cd_q["pct_change"] == 0:
        cd_delta = 0
        cd_delta_desc = f"Flat vs ₹{cd_q['prev_close']:,.2f} · {cd_fetched_at}"
    else:
        cd_delta = f"{cd_q['pct_change']:+.2f}%"
        cd_delta_desc = f"vs ₹{cd_q['prev_close']:,.2f} · {cd_fetched_at}"

with st.grid(4, gap="medium", row_height=115):
    st.metric("Market cap", ui_utils.fmt_cr(row.get("market_cap_cr")), border=True, height="stretch")
    st.metric(
        "Live price" if cd_q else "Current price",
        ui_utils.fmt_num(cd_price_val, prefix="₹"),
        delta=cd_delta,
        delta_description=cd_delta_desc,
        border=True,
        height="stretch",
    )
    st.metric("EPS", ui_utils.fmt_num(row.get("eps"), prefix="₹"), border=True, height="stretch")
    st.metric("Operating profit margin", ui_utils.fmt_num(row.get("opm_pct"), suffix="%"), border=True, height="stretch")

    st.metric(
        "Revenue growth (YoY/TTM)",
        ui_utils.fmt_num(row.get("revenue_growth_yoy"), suffix="%"),
        f"3Y CAGR: {ui_utils.fmt_num(row.get('revenue_growth_3y'), suffix='%')}",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Net profit growth (YoY/TTM)",
        ui_utils.fmt_num(row.get("net_profit_growth_yoy"), suffix="%"),
        f"3Y CAGR: {ui_utils.fmt_num(row.get('net_profit_growth_3y'), suffix='%')}",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric("ROE", ui_utils.fmt_num(row.get("roe"), suffix="%"), border=True, height="stretch")
    st.metric("ROCE", ui_utils.fmt_num(row.get("roce"), suffix="%"), border=True, height="stretch")

    st.metric("Debt to equity", ui_utils.fmt_num(row.get("debt_to_equity"), suffix="x"), border=True, height="stretch")
    st.metric("P/E ratio", ui_utils.fmt_num(row.get("pe_ratio"), suffix="x"), border=True, height="stretch")
    st.metric("P/B ratio", ui_utils.fmt_num(row.get("pb_ratio"), suffix="x"), border=True, height="stretch")
    st.metric("Free cash flow", ui_utils.fmt_cr(row.get("free_cash_flow_cr")), border=True, height="stretch")

    st.metric("Promoter holding", ui_utils.fmt_num(row.get("promoter_holding_pct"), suffix="%"), border=True, height="stretch")
    st.metric(
        "Promoter pledging",
        ui_utils.fmt_num(row.get("promoter_pledge_pct"), suffix="%"),
        ui_utils.pledge_risk_label(row.get("promoter_pledge_pct")),
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric("52W high / low", f"{ui_utils.fmt_num(row.get('high_52w'), prefix='₹', decimals=0)} / {ui_utils.fmt_num(row.get('low_52w'), prefix='₹', decimals=0)}", border=True, height="stretch")
    st.metric("Dividend yield", ui_utils.fmt_num(row.get("dividend_yield_pct"), suffix="%"), border=True, height="stretch")

# Historical charts
hist = ui_utils.cached_company_history(selected_key)
if not hist.empty:
    c1, c2 = st.columns(2)

    # Chart 1: Sales, Operating Profit, Net Profit
    with c1:
        with st.container(border=True):
            ui_utils.card_header("Revenue & profit trajectory", "Annual & TTM figures (₹ Cr)")
            pl_wide = (
                hist[(hist["section"] == "profit_loss") & (hist["metric"].isin(["Sales", "Operating Profit", "Net Profit"]))]
                .pivot_table(index=["period_order", "period"], columns="metric", values="value", aggfunc="first")
                .reset_index()
                .sort_values("period_order")
            )
            if not pl_wide.empty:
                pl_wide["period"] = pl_wide["period"].astype(str)
                pl_wide = pl_wide.drop(columns=["period_order"])
                series_names = [m for m in ["Sales", "Operating Profit", "Net Profit"] if m in pl_wide.columns]
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 60, "right": 20, "top": 40, "bottom": 40},
                        "dataset": {"source": pl_wide},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "₹ Cr"},
                        "series": [
                            {"type": "bar", "name": m, "encode": {"x": "period", "y": m}}
                            for m in series_names
                        ],
                    },
                    height=330,
                    key=f"cd_pl_{selected_key}",
                    alt="Multi-year sales, operating profit, and net profit bar chart",
                )
            else:
                st.caption("No historical P&L table available.")

    # Chart 2: OPM % & ROCE %
    with c2:
        with st.container(border=True):
            ui_utils.card_header("Operating margin & capital return", "OPM % and ROCE % over fiscal years")
            opm_df = hist[(hist["section"] == "profit_loss") & (hist["metric"] == "OPM %")]
            roce_df = hist[(hist["section"] == "ratios") & (hist["metric"] == "ROCE %")]
            combined = pd.concat([opm_df, roce_df], ignore_index=True)
            if not combined.empty:
                mr_wide = (
                    combined.pivot_table(index=["period_order", "period"], columns="metric", values="value", aggfunc="first")
                    .reset_index()
                    .sort_values("period_order")
                )
                mr_wide["period"] = mr_wide["period"].astype(str)
                mr_wide = mr_wide.drop(columns=["period_order"])
                mr_series = [m for m in ["OPM %", "ROCE %"] if m in mr_wide.columns]
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 50, "right": 20, "top": 40, "bottom": 40},
                        "dataset": {"source": mr_wide},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "%"},
                        "series": [
                            {"type": "line", "name": m, "smooth": True, "encode": {"x": "period", "y": m}}
                            for m in mr_series
                        ],
                    },
                    height=330,
                    key=f"cd_mr_{selected_key}",
                    alt="Historical trend of operating profit margin percentage and ROCE percentage",
                )
            else:
                st.caption("No historical OPM or ROCE series available.")

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            ui_utils.card_header("Free cash flow & borrowings", "Annual cash generation vs debt (₹ Cr)")
            cf_bs = hist[
                ((hist["section"] == "cash_flow") & (hist["metric"].isin(["Free Cash Flow", "Operating Cash Flow"])))
                | ((hist["section"] == "balance_sheet") & (hist["metric"] == "Borrowings"))
            ]
            if not cf_bs.empty:
                cf_wide = (
                    cf_bs.pivot_table(index=["period_order", "period"], columns="metric", values="value", aggfunc="first")
                    .reset_index()
                    .sort_values("period_order")
                )
                cf_wide["period"] = cf_wide["period"].astype(str)
                cf_wide = cf_wide.drop(columns=["period_order"])
                cf_series = [m for m in ["Operating Cash Flow", "Free Cash Flow", "Borrowings"] if m in cf_wide.columns]
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 60, "right": 20, "top": 40, "bottom": 40},
                        "dataset": {"source": cf_wide},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "₹ Cr"},
                        "series": [
                            {"type": "bar", "name": m, "encode": {"x": "period", "y": m}}
                            for m in cf_series
                        ],
                    },
                    height=320,
                    key=f"cd_cf_{selected_key}",
                    alt="Historical operating cash flow, free cash flow, and borrowings comparison",
                )
            else:
                st.caption("No cash flow or borrowings history available.")

    with c4:
        with st.container(border=True):
            ui_utils.card_header("Shareholding pattern trend", "Quarterly ownership breakdown (%)")
            sh_df = hist[hist["section"] == "shareholding"]
            if not sh_df.empty:
                sh_wide = (
                    sh_df.pivot_table(index=["period_order", "period"], columns="metric", values="value", aggfunc="first")
                    .reset_index()
                    .sort_values("period_order")
                )
                sh_wide["period"] = sh_wide["period"].astype(str)
                sh_wide = sh_wide.drop(columns=["period_order"])
                sh_series = [m for m in ["Promoters %", "FIIs %", "DIIs %", "Public %"] if m in sh_wide.columns]
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 50, "right": 20, "top": 40, "bottom": 40},
                        "dataset": {"source": sh_wide},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "max": 100, "name": "%"},
                        "series": [
                            {"type": "line", "name": m, "stack": "shp", "areaStyle": {"opacity": 0.25}, "encode": {"x": "period", "y": m}}
                            for m in sh_series
                        ],
                    },
                    height=320,
                    key=f"cd_shp_{selected_key}",
                    alt="Quarterly shareholding pattern trend across promoters, FIIs, DIIs, and public",
                )
            else:
                st.caption("No quarterly shareholding trend available.")

# Recent Institutional Bulk/Block Deals & Promoter Pledges (from companion nse_dashboard.db when connected)
inst_activity = ui_utils.cached_stock_institutional_activity(
    str(row.get("nse_symbol") or ""),
    str(row.get("bse_code") or ""),
    str(row.get("isin") or ""),
)
deals_df = inst_activity["deals"]
pledges_df = inst_activity["pledges"]

if not deals_df.empty or not pledges_df.empty:
    ia_c1, ia_c2 = st.columns(2)
    with ia_c1:
        with st.container(border=True):
            ui_utils.card_header(
                f"Recent bulk & block deals ({len(deals_df)})",
                "Large institutional & prop transactions recorded in nse_dashboard.db",
            )
            if deals_df.empty:
                st.caption("No recent NSE or BSE bulk/block deals recorded for this stock.")
            else:
                st.dataframe(
                    deals_df,
                    hide_index=True,
                    height=240,
                    column_config={
                        "exchange": st.column_config.TextColumn("Exch", width="small"),
                        "trade_date": st.column_config.TextColumn("Date"),
                        "deal_type": st.column_config.TextColumn("Type", width="small"),
                        "client_name": st.column_config.TextColumn("Client"),
                        "investor_group": st.column_config.TextColumn("Group"),
                        "buy_sell": st.column_config.TextColumn("Side", width="small"),
                        "quantity": st.column_config.NumberColumn("Qty", format="%,d"),
                        "price": st.column_config.NumberColumn("Price", format="₹%,.2f"),
                        "value_cr": st.column_config.NumberColumn("Value", format="₹%,.2f Cr"),
                    },
                    alt=f"Recent bulk and block deals for {row.get('company_name')}",
                )
    with ia_c2:
        with st.container(border=True):
            ui_utils.card_header(
                f"Recent promoter pledge disclosures ({len(pledges_df)})",
                "Latest pledge, unpledge, and invocation filings",
            )
            if pledges_df.empty:
                st.caption("No recent promoter pledge or unpledge filings recorded for this stock.")
            else:
                st.dataframe(
                    pledges_df,
                    hide_index=True,
                    height=240,
                    column_config={
                        "exchange": st.column_config.TextColumn("Exch", width="small"),
                        "trans_date": st.column_config.TextColumn("Date"),
                        "promoter_name": st.column_config.TextColumn("Promoter"),
                        "action_type": st.column_config.TextColumn("Action", width="small"),
                        "quantity": st.column_config.NumberColumn("Shares", format="%,d"),
                        "pct_equity": st.column_config.NumberColumn("Equity %", format="%.2f%%"),
                        "post_pledge_pct": st.column_config.NumberColumn("Post Pledge %", format="%.2f%%"),
                        "lender": st.column_config.TextColumn("Lender"),
                    },
                    alt=f"Recent promoter pledge disclosures for {row.get('company_name')}",
                )
