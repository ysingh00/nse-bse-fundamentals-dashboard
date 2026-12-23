"""Virtual paper trading wallet with live orders, trendlines, history, and buy/sell signals."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import paper_trading as pt
import ui_utils

pt.init_wallet_db()


@st.cache_data(ttl="5m", max_entries=60)
def _cached_indicator_history(yf_ticker: str) -> tuple[pd.DataFrame, dict]:
    """Fetch 5-year daily OHLCV from Yahoo Finance and compute trading indicators."""
    try:
        import yfinance as yf

        hist = yf.Ticker(yf_ticker).history(period="5y", interval="1d", auto_adjust=False)
        if hist is None or hist.empty:
            return pd.DataFrame(), {"verdict": "HOLD", "score": 50, "summary": "No price history returned.", "signals": []}
        return pt.compute_trading_indicators(hist)
    except Exception as exc:
        return pd.DataFrame(), {
            "verdict": "HOLD",
            "score": 50,
            "summary": f"Price history unavailable ({type(exc).__name__}).",
            "signals": [],
        }


# Header
with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("Paper wallet & trading simulator", icon=":material/account_balance_wallet:", anchor=False)
        st.caption(
            "Simulate real buying & selling with virtual cash, live orders, trendlines, price history, and technical buy/sell predictions."
        )
    hdr_actions = st.container(horizontal=True, horizontal_alignment="right", width="content")
    if hdr_actions.button("Refresh live prices", icon=":material/refresh:", type="secondary"):
        ui_utils.cached_live_quotes.clear()
        _cached_indicator_history.clear()
        st.rerun()

# Load universe and wallet
companies_df = ui_utils.cached_companies_df()
wallet = pt.get_wallet_state()
positions_df = pt.get_positions_df()
pending_df = pt.get_orders_df(status="PENDING")

# Fetch live prices for all holdings + pending orders in one batch
held_tickers = positions_df["yf_ticker"].tolist() if not positions_df.empty else []
pend_tickers = pending_df["yf_ticker"].tolist() if not pending_df.empty else []

# Build stock selector list
if companies_df.empty:
    st.info("No stocks found in fundamentals.db yet. Run a sync on Data sync & coverage first.", icon=":material/info:")
    st.stop()

universe = companies_df[
    (companies_df["nse_symbol"].notna() & (companies_df["nse_symbol"].astype(str).str.strip() != ""))
    | (companies_df["bse_code"].notna() & (companies_df["bse_code"].astype(str).str.strip() != ""))
].copy()
universe["display_sym"] = universe["nse_symbol"].fillna(universe["bse_code"]).astype(str).str.strip().str.upper()
universe["yf_ticker"] = [
    ui_utils.build_yf_ticker(n, b) for n, b in zip(universe["nse_symbol"], universe["bse_code"])
]
universe = universe[universe["yf_ticker"] != ""].drop_duplicates(subset=["display_sym"]).reset_index(drop=True)
sym_list = universe["display_sym"].tolist()
sym_meta = universe.set_index("display_sym").to_dict(orient="index")

# Support ?symbol=... query param or default to RELIANCE
url_sym = str(st.query_params.get("symbol") or "").strip().upper()
if url_sym in sym_meta and st.session_state.get("_pw_last_url_sym") != url_sym:
    st.session_state["pw_symbol"] = url_sym
    st.session_state["_pw_last_url_sym"] = url_sym
elif "pw_symbol" not in st.session_state:
    st.session_state["pw_symbol"] = "RELIANCE" if "RELIANCE" in sym_meta else sym_list[0]

# Fetch live quote for selected stock + all held & pending tickers in one cached call
selected_sym_preview = str(st.session_state.get("pw_symbol") or sym_list[0])
selected_tk_preview = str(sym_meta.get(selected_sym_preview, {}).get("yf_ticker") or "")
all_quote_tickers = tuple(dict.fromkeys([selected_tk_preview] + held_tickers + pend_tickers))
live_quotes, fetched_at = ui_utils.cached_live_quotes(all_quote_tickers)

# Auto-check pending limit orders against latest live quotes
if not pending_df.empty and live_quotes:
    auto_fills = pt.check_and_fill_limit_orders(live_quotes)
    if auto_fills:
        for msg in auto_fills:
            st.toast(msg, icon=":material/check_circle:")
        wallet = pt.get_wallet_state()
        positions_df = pt.get_positions_df()
        pending_df = pt.get_orders_df(status="PENDING")

# Compute live portfolio KPIs
cash_bal = float(wallet["cash_balance"])
start_cash = float(wallet["starting_cash"])
realized_pnl = float(wallet["realized_pnl"])

invested_cost = 0.0
current_holdings_val = 0.0
if not positions_df.empty:
    for _, pos in positions_df.iterrows():
        q_pos = live_quotes.get(str(pos["yf_ticker"]))
        lp = float(q_pos["price"]) if q_pos else float(pos["avg_price"])
        invested_cost += int(pos["qty"]) * float(pos["avg_price"])
        current_holdings_val += int(pos["qty"]) * lp

unrealized_pnl = current_holdings_val - invested_cost
total_equity = cash_bal + current_holdings_val
total_pnl = total_equity - start_cash
total_pnl_pct = (total_pnl / start_cash * 100.0) if start_cash > 0 else 0.0

with st.grid(4, gap="medium", row_height=115):
    st.metric(
        "Total portfolio value",
        f"₹{total_equity:,.2f}",
        delta=0 if abs(total_pnl) < 0.01 else f"{total_pnl_pct:+.2f}%",
        delta_description=f"Start ₹{start_cash:,.0f}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Available virtual cash",
        f"₹{cash_bal:,.2f}",
        f"{len(pending_df)} pending order(s)",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Invested value (live)",
        f"₹{current_holdings_val:,.2f}",
        f"Cost ₹{invested_cost:,.0f} · {len(positions_df)} stock(s)",
        delta_color="off",
        border=True,
        height="stretch",
    )
    pnl_delta_str = 0 if abs(total_pnl) < 0.01 else f"₹{total_pnl:+,.2f}"
    st.metric(
        "Total P&L (Unrealized + Realized)",
        f"₹{total_pnl:+,.2f}",
        delta=pnl_delta_str,
        delta_description=f"Realized ₹{realized_pnl:+,.2f}",
        border=True,
        height="stretch",
    )

# Stock picker & active symbol info
def _on_symbol_change() -> None:
    chosen = st.session_state.get("pw_symbol")
    if chosen in sym_meta:
        st.session_state["_pw_last_url_sym"] = chosen
        st.query_params["symbol"] = chosen


with st.container(border=True):
    pick_c1, pick_c2, pick_c3 = st.columns([3, 2, 2], vertical_alignment="bottom")
    selected_sym = pick_c1.selectbox(
        "Select stock to trade & analyze",
        options=sym_list,
        format_func=lambda s: f"{s} — {sym_meta[s].get('company_name', s)}",
        key="pw_symbol",
        on_change=_on_symbol_change,
    )
    meta = sym_meta[selected_sym]
    company_name = str(meta.get("company_name") or selected_sym)
    yf_tk = str(meta.get("yf_ticker"))

    # Fetch quote & 5Y history for selected stock
    q = live_quotes.get(yf_tk)
    if not q:
        extra_q, fetched_at = ui_utils.cached_live_quotes((yf_tk,))
        q = extra_q.get(yf_tk)
    hist_df, sig_info = _cached_indicator_history(yf_tk)

    db_price = float(meta["current_price"]) if pd.notna(meta.get("current_price")) else 0.0
    live_price = float(q["price"]) if q else (float(sig_info.get("last_close", 0.0)) or db_price)
    prev_close = float(q["prev_close"]) if q else live_price
    day_chg = live_price - prev_close
    day_pct = (day_chg / prev_close * 100.0) if prev_close > 0 else 0.0

    pick_c2.metric(
        f"{selected_sym} live price ({yf_tk})",
        f"₹{live_price:,.2f}" if live_price > 0 else "Unavailable",
        delta=0 if abs(day_pct) < 0.001 else f"{day_pct:+.2f}%",
        delta_description=f"{day_chg:+.2f} vs ₹{prev_close:,.2f} · {fetched_at}",
    )

    verdict = str(sig_info.get("verdict", "HOLD"))
    score = int(sig_info.get("score", 50))
    if verdict in {"STRONG BUY", "BUY"}:
        v_badge = f":green-badge[:material/trending_up: {verdict} ({score}/100)]"
    elif verdict in {"STRONG SELL", "SELL"}:
        v_badge = f":red-badge[:material/trending_down: {verdict} ({score}/100)]"
    else:
        v_badge = f":orange-badge[:material/swap_horiz: {verdict} ({score}/100)]"

    with pick_c3:
        st.caption("Indicator prediction")
        st.markdown(f"**{v_badge}**")
        st.caption(sig_info.get("summary", ""))

# Main Trading Terminal: Chart (Left) + Live Order Ticket (Right)
col_chart, col_ticket = st.columns([2.25, 1.0], gap="medium")

with col_chart:
    with st.container(border=True):
        ch_ctrl = ui_utils.card_header(
            f"Price history, trendlines & buy/sell signals — {selected_sym}",
            "Blue = Price · Teal = 20 EMA · Green = 50 DMA · Amber = 200 DMA · Triangles = EMA20/DMA50 crossovers",
        )
        horizon = ch_ctrl.segmented_control(
            "Horizon",
            ["1M", "3M", "6M", "1Y", "3Y", "5Y"],
            default="6M",
            required=True,
            label_visibility="collapsed",
            key="pw_horizon",
        )
        show_bb = ch_ctrl.toggle("Bollinger Bands", value=False, key="pw_show_bb")

        if hist_df.empty:
            st.info(f"Price history unavailable for **{selected_sym}** right now.", icon=":material/show_chart:")
        else:
            days_map = {"1M": 32, "3M": 93, "6M": 185, "1Y": 366, "3Y": 365 * 3, "5Y": 365 * 6}
            max_dt = pd.to_datetime(hist_df["date"].iloc[-1])
            cutoff = (max_dt - pd.Timedelta(days=days_map[str(horizon)])).strftime("%Y-%m-%d")
            view_df = hist_df[hist_df["date"] >= cutoff].copy()
            if view_df.empty:
                view_df = hist_df.copy()

            series = [
                {
                    "type": "line",
                    "name": "Price",
                    "showSymbol": False,
                    "itemStyle": {"color": "#2563EB"},
                    "lineStyle": {"width": 2.2, "color": "#2563EB"},
                    "areaStyle": {"opacity": 0.08, "color": "#2563EB"},
                    "encode": {"x": "date", "y": "Close"},
                },
                {
                    "type": "line",
                    "name": "20 EMA",
                    "showSymbol": False,
                    "itemStyle": {"color": "#0F9D8A"},
                    "lineStyle": {"width": 1.4, "color": "#0F9D8A"},
                    "encode": {"x": "date", "y": "EMA 20"},
                },
                {
                    "type": "line",
                    "name": "50 DMA",
                    "showSymbol": False,
                    "itemStyle": {"color": "#16A34A"},
                    "lineStyle": {"width": 1.5, "color": "#16A34A"},
                    "encode": {"x": "date", "y": "DMA 50"},
                },
                {
                    "type": "line",
                    "name": "200 DMA",
                    "showSymbol": False,
                    "itemStyle": {"color": "#F59E0B"},
                    "lineStyle": {"width": 1.5, "type": "dashed", "color": "#F59E0B"},
                    "encode": {"x": "date", "y": "DMA 200"},
                },
                {
                    "type": "scatter",
                    "name": "Buy Signal",
                    "symbol": "triangle",
                    "symbolSize": 11,
                    "itemStyle": {"color": "#16A34A"},
                    "encode": {"x": "date", "y": "Buy Signal"},
                },
                {
                    "type": "scatter",
                    "name": "Sell Signal",
                    "symbol": "triangle",
                    "symbolRotate": 180,
                    "symbolSize": 11,
                    "itemStyle": {"color": "#DC2626"},
                    "encode": {"x": "date", "y": "Sell Signal"},
                },
            ]

            cols_needed = ["date", "Close", "EMA 20", "DMA 50", "DMA 200", "Buy Signal", "Sell Signal"]
            if show_bb:
                cols_needed.extend(["BB Upper", "BB Lower"])
                series.extend([
                    {
                        "type": "line",
                        "name": "BB Upper",
                        "showSymbol": False,
                        "itemStyle": {"color": "#8E90A2"},
                        "lineStyle": {"width": 1.0, "type": "dotted", "color": "#8E90A2"},
                        "encode": {"x": "date", "y": "BB Upper"},
                    },
                    {
                        "type": "line",
                        "name": "BB Lower",
                        "showSymbol": False,
                        "itemStyle": {"color": "#8E90A2"},
                        "lineStyle": {"width": 1.0, "type": "dotted", "color": "#8E90A2"},
                        "encode": {"x": "date", "y": "BB Lower"},
                    },
                ])

            st.echarts_chart(
                {
                    "legend": {"top": 0, "type": "scroll"},
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 60, "right": 20, "top": 36, "bottom": 48},
                    "dataset": {"source": view_df[cols_needed]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "scale": True},
                    "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 4}],
                    "series": series,
                },
                height=340,
                key=f"pw_trend_chart_{selected_sym}_{horizon}_{show_bb}",
                alt=f"{horizon} price history with trendlines and buy/sell crossover markers for {selected_sym}",
            )

            # Volume sub-chart
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 60, "right": 20, "top": 8, "bottom": 24},
                    "dataset": {"source": view_df[["date", "Volume"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Volume",
                            "itemStyle": {"color": "#6366F1"},
                            "encode": {"x": "date", "y": "Volume"},
                        }
                    ],
                },
                height=105,
                key=f"pw_vol_chart_{selected_sym}_{horizon}",
                alt=f"{horizon} daily trading volume for {selected_sym}",
            )

            if sig_info.get("support_est") and sig_info.get("resistance_est"):
                st.caption(
                    f"Est. support: **₹{sig_info['support_est']:,.2f}** · "
                    f"Est. resistance: **₹{sig_info['resistance_est']:,.2f}** · "
                    f"RSI (14): **{sig_info.get('rsi', '—')}** · "
                    f"MACD: **{sig_info.get('macd', '—')}**"
                )

with col_ticket:
    with st.container(border=True):
        ui_utils.card_header(
            f"Order ticket · {selected_sym}",
            f"Live price: ₹{live_price:,.2f}",
        )

        # Current position in this stock
        pos_match = positions_df[positions_df["symbol"] == selected_sym] if not positions_df.empty else pd.DataFrame()
        held_qty = int(pos_match["qty"].iloc[0]) if not pos_match.empty else 0
        held_avg = float(pos_match["avg_price"].iloc[0]) if not pos_match.empty else 0.0
        if held_qty > 0:
            pos_pnl = (live_price - held_avg) * held_qty
            st.caption(f"Holding **{held_qty:,}** shares · Avg ₹{held_avg:,.2f} · P&L **₹{pos_pnl:+,.2f}**")
        else:
            st.caption("No open position in this stock yet.")

        side = st.segmented_control(
            "Order side",
            ["BUY", "SELL"],
            default="BUY",
            required=True,
            key="pw_side",
        )
        order_type = st.segmented_control(
            "Order type",
            ["MARKET", "LIMIT"],
            default="MARKET",
            required=True,
            key="pw_order_type",
        )

        # Preset quantity buttons
        def _set_qty_pct(pct: float) -> None:
            if side == "BUY" and live_price > 0:
                max_q = int((cash_bal * pct) // live_price)
                st.session_state["pw_qty"] = max(1, max_q)
            elif side == "SELL" and held_qty > 0:
                st.session_state["pw_qty"] = max(1, int(held_qty * pct))

        st.session_state.setdefault("pw_qty", 1)
        qty = int(
            st.number_input(
                "Quantity (shares)",
                min_value=1,
                step=1,
                key="pw_qty",
            )
        )
        pq1, pq2, pq3 = st.columns(3)
        pq1.button("25%", on_click=_set_qty_pct, args=(0.25,), width="stretch", key="pw_pct_25")
        pq2.button("50%", on_click=_set_qty_pct, args=(0.50,), width="stretch", key="pw_pct_50")
        pq3.button("Max", on_click=_set_qty_pct, args=(1.0,), width="stretch", key="pw_pct_100")

        limit_price: float | None = None
        if order_type == "LIMIT":
            default_lim = round(live_price * (0.99 if side == "BUY" else 1.01), 2) if live_price > 0 else 100.0
            limit_price = float(
                st.number_input(
                    "Limit price (₹)",
                    min_value=0.05,
                    value=default_lim,
                    step=0.5,
                    key=f"pw_limit_{selected_sym}_{side}",
                )
            )
            eff_price = limit_price
            st.caption(
                f"Triggers when live price {'<=' if side == 'BUY' else '>='} ₹{limit_price:,.2f}."
            )
        else:
            eff_price = live_price

        est_val = qty * eff_price
        after_cash = (cash_bal - est_val) if side == "BUY" else (cash_bal + est_val)

        st.table(
            {
                "Order value": f"₹{est_val:,.2f}",
                "Available cash": f"₹{cash_bal:,.2f}",
                "Est. cash after": f"₹{after_cash:,.2f}",
            },
            border="horizontal",
            alt="Estimated order cost and remaining virtual cash",
        )

        btn_label = f"{side} {qty:,} {selected_sym} ({order_type})"
        can_submit = live_price > 0 and (
            (side == "BUY" and est_val <= cash_bal + 0.01) or (side == "SELL" and qty <= held_qty)
        )
        if not can_submit and live_price > 0:
            if side == "BUY":
                st.warning("Insufficient virtual cash for this quantity.", icon=":material/account_balance_wallet:")
            else:
                st.warning(f"You hold {held_qty:,} share(s); lower the quantity to sell.", icon=":material/info:")

        if st.button(
            btn_label,
            icon=":material/shopping_cart:" if side == "BUY" else ":material/sell:",
            type="primary",
            width="stretch",
            disabled=not can_submit,
            key="pw_submit_order",
        ):
            ok, msg = pt.place_order(
                symbol=selected_sym,
                company_name=company_name,
                yf_ticker=yf_tk,
                side=str(side),
                order_type=str(order_type),
                qty=qty,
                live_price=live_price,
                limit_price=limit_price,
            )
            if ok:
                st.toast(msg, icon=":material/check_circle:")
                st.rerun()
            else:
                st.error(msg, icon=":material/error:")

        st.caption(
            "Virtual money only — prices from Yahoo Finance. Buy/sell predictions are educational technical indicators, not financial advice."
        )

# Bottom Tabs: Holdings / Live Orders / History / Indicators
view_tab = st.segmented_control(
    "Wallet view",
    ["Holdings", "Live / Pending Orders", "Order History", "Indicators & Signals"],
    default="Holdings",
    required=True,
    key="pw_bottom_tab",
)

if view_tab == "Holdings":
    with st.container(border=True):
        ui_utils.card_header(
            f"Open holdings ({len(positions_df)})",
            "Mark-to-market using live prices with day % change and unrealized P&L.",
        )
        if positions_df.empty:
            st.info("Your virtual portfolio is empty. Use the Order ticket above to buy your first stock!", icon=":material/wallet:")
        else:
            rows = []
            for _, pos in positions_df.iterrows():
                tk = str(pos["yf_ticker"])
                q_pos = live_quotes.get(tk)
                lp = float(q_pos["price"]) if q_pos else float(pos["avg_price"])
                day_p = float(q_pos["pct_change"]) if q_pos else 0.0
                avg_p = float(pos["avg_price"])
                qty_h = int(pos["qty"])
                cur_val = lp * qty_h
                pnl = (lp - avg_p) * qty_h
                pnl_pct = ((lp - avg_p) / avg_p * 100.0) if avg_p > 0 else 0.0
                rows.append({
                    "symbol": pos["symbol"],
                    "company_name": pos["company_name"],
                    "qty": qty_h,
                    "avg_price": round(avg_p, 2),
                    "live_price": round(lp, 2),
                    "price_change_pct": round(day_p, 2),
                    "price_trend": ui_utils.price_trend_label(day_p),
                    "current_value": round(cur_val, 2),
                    "unrealized_pnl": round(pnl, 2),
                    "pnl_pct": round(pnl_pct, 2),
                })
            hold_df = pd.DataFrame(rows)
            hold_sigs = ui_utils.cached_batch_signals(tuple(positions_df["yf_ticker"].tolist()))
            hold_df["action_badge"] = [
                [str(hold_sigs.get(str(tk), {}).get("action", "HOLD"))]
                for tk in positions_df["yf_ticker"]
            ]

            def _color_pnl(v: object) -> str:
                if v is None or pd.isna(v):
                    return ""
                n = float(v)
                if n > 0:
                    return "color: #16A34A; font-weight: 600;"
                if n < 0:
                    return "color: #DC2626; font-weight: 600;"
                return "color: #71727F;"

            styled_hold = ui_utils.apply_price_change_style(hold_df.style, hold_df.columns)
            styled_hold = styled_hold.map(_color_pnl, subset=["unrealized_pnl", "pnl_pct"])

            st.dataframe(
                styled_hold,
                hide_index=True,
                alt="Open paper trading holdings with live price, percentage change, up or down indicator, and unrealized P&L",
                column_config={
                    "symbol": st.column_config.TextColumn("Symbol", pinned=True),
                    "company_name": st.column_config.TextColumn("Company"),
                    "qty": st.column_config.NumberColumn("Qty", format="%d"),
                    "avg_price": st.column_config.NumberColumn("Avg Buy (₹)", format="₹%,.2f"),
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
                    "current_value": st.column_config.NumberColumn("Live Value (₹)", format="₹%,.2f"),
                    "unrealized_pnl": st.column_config.NumberColumn("Unrealized P&L (₹)", format="₹%+,.2f"),
                    "pnl_pct": st.column_config.NumberColumn("P&L %", format="%+.2f%%"),
                },
            )

elif view_tab == "Live / Pending Orders":
    with st.container(border=True):
        ui_utils.card_header(
            f"Pending limit orders ({len(pending_df)})",
            "Automatically fill when live price crosses your limit target, or execute/cancel manually.",
        )
        if pending_df.empty:
            st.info("No pending limit orders right now. Switch Order type to LIMIT to place one.", icon=":material/schedule:")
        else:
            for _, row in pending_df.iterrows():
                oid = int(row["id"])
                sym_o = str(row["symbol"])
                tk_o = str(row["yf_ticker"])
                q_o = live_quotes.get(tk_o)
                lp_o = float(q_o["price"]) if q_o else 0.0
                lim_o = float(row["limit_price"] or 0.0)
                with st.container(border=True):
                    oc1, oc2, oc3, oc4 = st.columns([3, 2, 1.2, 1.2], vertical_alignment="center")
                    side_badge = ":green-badge[BUY]" if row["side"] == "BUY" else ":red-badge[SELL]"
                    oc1.markdown(f"**#{oid} · {sym_o}** {side_badge} · {int(row['qty']):,} shares @ Limit **₹{lim_o:,.2f}**")
                    oc1.caption(f"Placed {row['created_at']} · {row['notes']}")
                    oc2.markdown(f"Live price: **₹{lp_o:,.2f}**" if lp_o > 0 else "Live price: unavailable")
                    if oc3.button("Fill now", key=f"pw_fill_{oid}", type="secondary", width="stretch", disabled=lp_o <= 0):
                        ok, msg = pt.execute_pending_order_now(oid, lp_o)
                        st.toast(msg, icon=":material/check_circle:" if ok else ":material/error:")
                        st.rerun()
                    if oc4.button("Cancel", key=f"pw_cancel_{oid}", type="tertiary", width="stretch"):
                        ok, msg = pt.cancel_order(oid)
                        st.toast(msg, icon=":material/cancel:")
                        st.rerun()

elif view_tab == "Order History":
    with st.container(border=True):
        ui_utils.card_header("Executed & cancelled orders", "Full audit trail of your simulated trades.")
        hist_orders = pt.get_orders_df()
        if hist_orders.empty:
            st.info("No orders placed yet.", icon=":material/receipt_long:")
        else:
            show_ord = hist_orders[
                ["id", "created_at", "symbol", "side", "order_type", "qty", "limit_price", "executed_price", "total_value", "realized_pnl", "status", "notes"]
            ]
            st.dataframe(
                show_ord,
                hide_index=True,
                alt="Paper wallet order execution history",
                column_config={
                    "id": st.column_config.NumberColumn("#", format="%d"),
                    "created_at": st.column_config.TextColumn("Time"),
                    "symbol": st.column_config.TextColumn("Symbol", pinned=True),
                    "side": st.column_config.TextColumn("Side"),
                    "order_type": st.column_config.TextColumn("Type"),
                    "qty": st.column_config.NumberColumn("Qty", format="%d"),
                    "limit_price": st.column_config.NumberColumn("Limit (₹)", format="₹%,.2f"),
                    "executed_price": st.column_config.NumberColumn("Executed (₹)", format="₹%,.2f"),
                    "total_value": st.column_config.NumberColumn("Total (₹)", format="₹%,.2f"),
                    "realized_pnl": st.column_config.NumberColumn("Realized P&L", format="₹%+,.2f"),
                    "status": st.column_config.TextColumn("Status"),
                    "notes": st.column_config.TextColumn("Notes"),
                },
            )

else:  # Indicators & Signals
    with st.container(border=True):
        ui_utils.card_header(
            f"Technical buy/sell prediction breakdown — {selected_sym}",
            f"Composite verdict: {verdict} ({score}/100) · {sig_info.get('summary', '')}",
        )
        sigs = sig_info.get("signals") or []
        if not sigs:
            st.info("No indicator signals available for this stock.", icon=":material/analytics:")
        else:
            sig_df = pd.DataFrame(sigs)

            def _color_sig(v: object) -> str:
                s = str(v or "")
                if "Bullish" in s:
                    return "color: #16A34A; font-weight: 600;"
                if "Bearish" in s:
                    return "color: #DC2626; font-weight: 600;"
                return "color: #71727F;"

            st.dataframe(
                sig_df.style.map(_color_sig, subset=["Signal"]),
                hide_index=True,
                alt=f"Technical indicator breakdown and buy or sell prediction signals for {selected_sym}",
            )

        st.divider()
        st.markdown("**Reset virtual wallet**")
        rc1, rc2 = st.columns([2, 1], vertical_alignment="bottom")
        new_cap = rc1.number_input(
            "Starting virtual capital (₹)",
            min_value=10_000.0,
            value=float(start_cash),
            step=50_000.0,
            key="pw_reset_cap",
        )
        if rc2.button("Reset wallet", icon=":material/restart_alt:", type="secondary", width="stretch"):
            pt.reset_wallet(starting_cash=new_cap)
            st.toast(f"Wallet reset to ₹{new_cap:,.0f}!", icon=":material/restart_alt:")
            st.rerun()
