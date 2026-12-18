"""Data extraction pipeline controller and coverage monitor for all NSE & BSE companies."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import pipeline
import ui_utils

with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("Data sync & coverage", icon=":material/sync:", anchor=False)
        st.caption(
            "Manage resumable extraction from NSE India, BSE India, Screener.in, and Yahoo Finance."
        )

stats = ui_utils.cached_sync_stats()

with st.grid(4, gap="medium", row_height=115):
    st.metric("Total NSE & BSE universe", f"{stats['total']:,}", f"{stats['both_count']:,} on both exchanges", delta_color="off", border=True, height="stretch")
    st.metric("NSE / BSE coverage", f"{stats['nse_count']:,} / {stats['bse_count']:,}", f"{stats['nifty500_count']:,} NIFTY 500 flagged", delta_color="off", border=True, height="stretch")
    st.metric("Bulk SHP & pledge", f"{stats['shp_count']:,} / {stats['pledge_count']:,}", "Shareholding / pledge disclosed", delta_color="off", border=True, height="stretch")
    pending = max(0, stats["total"] - stats["synced_count"])
    st.metric("Deep fundamentals synced", f"{stats['synced_count']:,}", f"{pending:,} pending · {stats['error_count']:,} errors", delta_color="off", border=True, height="stretch")

c_left, c_right = st.columns(2)

with c_left:
    with st.container(border=True):
        ui_utils.card_header(
            "1. Refresh NSE & BSE master + bulk feeds",
            "Downloads EQUITY_L.csv, NIFTY 500, BSE ListofScripData, NSE bulk shareholding & bulk pledge",
        )
        if st.button(
            "Sync master universe & bulk feeds",
            icon=":material/cloud_download:",
            type="primary",
            width="stretch",
        ):
            with st.status("Syncing NSE & BSE master lists and bulk feeds...", expanded=True) as status:
                logs: list[str] = []

                def _log_uni(msg: str) -> None:
                    logs.append(msg)
                    st.write(msg)

                res = pipeline.sync_universe_and_bulk_exchange_data(progress_cb=_log_uni)
                st.cache_data.clear()
                status.update(
                    label=f"Universe synced: {res['total_universe']:,} companies ({res['bulk_shp_rows']:,} SHP, {res['bulk_pledge_rows']:,} pledge)",
                    state="complete",
                )
            st.rerun()

    with st.container(border=True):
        ui_utils.card_header(
            "3. Refresh specific symbols or BSE codes",
            "Comma-separated NSE symbols or BSE scrip codes (e.g. TATAMOTORS, ZOMATO, 532540)",
        )
        with st.form("sync_specific_form", border=False):
            sym_input = st.text_input(
                "Symbols or BSE codes",
                placeholder="RELIANCE, TCS, 532540, JSWSTEEL",
            )
            submit_syms = st.form_submit_button("Fetch selected companies", icon=":material/search:", width="stretch")

        if submit_syms and sym_input.strip():
            tokens = [t.strip() for t in sym_input.split(",") if t.strip()]
            prog = st.progress(0.0, text="Starting targeted sync...")
            res = pipeline.enrich_batch(
                symbols=tokens,
                include_synced=True,
                max_workers=2,
                progress_cb=lambda d, t, m: prog.progress(d / max(1, t), text=f"[{d}/{t}] {m}"),
            )
            st.cache_data.clear()
            st.success(f"Completed: {res['succeeded']}/{res['total']} succeeded.", icon=":material/check_circle:")

with c_right:
    with st.container(border=True):
        ui_utils.card_header(
            "2. Enrich fundamental batch (resumable)",
            "Pulls all 12 metrics & historical series per company with rate-limiting and checkpoints",
        )
        with st.form("batch_enrich_form", border=False):
            scope = st.selectbox(
                "Queue priority",
                options=["top_mcap", "nifty500", "pending_all"],
                format_func=lambda s: {
                    "top_mcap": "Top pending companies by Market Cap",
                    "nifty500": "NIFTY 500 pending companies",
                    "pending_all": "All remaining NSE & BSE companies",
                }[s],
            )
            batch_size = st.slider("Batch size (companies)", min_value=10, max_value=500, value=50, step=10)
            include_synced = st.checkbox("Re-sync already enriched companies", value=False)
            run_batch = st.form_submit_button("Run enrichment batch", icon=":material/play_arrow:", type="primary", width="stretch")

        if run_batch:
            prog_bar = st.progress(0.0, text="Preparing enrichment queue...")
            status_box = st.empty()

            def _on_progress(done: int, total: int, msg: str) -> None:
                prog_bar.progress(done / max(1, total), text=f"[{done}/{total}] {msg}")
                status_box.caption(f"Latest: {msg}")

            res = pipeline.enrich_batch(
                scope=scope,
                limit=int(batch_size),
                include_synced=include_synced,
                max_workers=2,
                progress_cb=_on_progress,
            )
            st.cache_data.clear()
            st.success(
                f"Batch finished: {res['succeeded']} succeeded, {res['failed']} failed out of {res['total']}.",
                icon=":material/check_circle:",
            )

        st.divider()
        st.markdown("**Full 5,300+ universe CLI sync (unattended)**")
        st.caption("For syncing all ~5,300 companies without browser session timeouts, run in terminal (resumable):")
        st.code(
            ".venv\\Scripts\\python.exe pipeline.py --scope pending_all --limit 5500 --workers 2",
            language="powershell",
        )

# Sync History Table
with st.container(border=True):
    ui_utils.card_header("Recent pipeline runs", "Audit log of master and fundamental enrichment batches")
    runs_df = pd.DataFrame(stats.get("recent_runs") or [])
    if runs_df.empty:
        st.caption("No sync runs logged yet.")
    else:
        st.dataframe(
            runs_df,
            hide_index=True,
            alt="Audit log of recent NSE and BSE data synchronization runs",
        )
