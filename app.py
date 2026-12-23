"""Entrypoint for the NSE & BSE Fundamentals Dashboard."""

from __future__ import annotations

import streamlit as st

import db

st.set_page_config(layout="wide", initial_sidebar_state="expanded")
db.init_db()

pages = [
    st.Page(
        "app_pages/screener.py",
        title="Stock screener",
        icon=":material/filter_alt:",
        default=True,
    ),
    st.Page(
        "app_pages/intraday_confluence.py",
        title="Intraday confluence",
        icon=":material/bolt:",
    ),
    st.Page(
        "app_pages/paper_wallet.py",
        title="Paper wallet",
        icon=":material/account_balance_wallet:",
    ),
    st.Page(
        "app_pages/company_detail.py",
        title="Company deep dive",
        icon=":material/monitoring:",
    ),
    st.Page(
        "app_pages/market_overview.py",
        title="Sector & pledge insights",
        icon=":material/pie_chart:",
    ),
    st.Page(
        "app_pages/data_sync.py",
        title="Data sync & coverage",
        icon=":material/sync:",
    ),
]

nav = st.navigation(pages)
nav.run()
