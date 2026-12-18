"""Automated unit tests for pipeline parsing and AppTest UI checks across all pages."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import db  # noqa: E402
import pipeline  # noqa: E402


def _seed_temp_db(tmp_dir: Path) -> Path:
    db_file = tmp_dir / "test_fundamentals.db"
    db.init_db(db_file)
    db.upsert_universe_rows(
        [
            {
                "company_key": "INE467B01029",
                "isin": "INE467B01029",
                "company_name": "Tata Consultancy Services Limited",
                "nse_symbol": "TCS",
                "bse_code": "532540",
                "bse_id": "TCS",
                "exchanges": "NSE & BSE",
                "series": "EQ",
                "bse_group": "A",
                "nifty500": 1,
                "sector": "Information Technology",
                "industry": "IT - Software",
                "face_value": 1.0,
                "market_cap_cr": 906331.0,
                "data_sources": "NSE, BSE, Screener.in",
                "sync_status": "synced",
            },
            {
                "company_key": "INE019A01038",
                "isin": "INE019A01038",
                "company_name": "JSW Steel Limited",
                "nse_symbol": "JSWSTEEL",
                "bse_code": "500228",
                "bse_id": "JSWSTEEL",
                "exchanges": "NSE & BSE",
                "series": "EQ",
                "bse_group": "A",
                "nifty500": 1,
                "sector": "Metals & Mining",
                "industry": "Steel",
                "face_value": 1.0,
                "market_cap_cr": 240000.0,
                "data_sources": "NSE, BSE, Screener.in",
                "sync_status": "synced",
            },
        ],
        db_path=db_file,
    )
    db.update_company_fundamentals(
        "INE467B01029",
        {
            "current_price": 2505.0,
            "eps": 142.64,
            "revenue_growth_yoy": 10.0,
            "revenue_growth_3y": 6.0,
            "net_profit_growth_yoy": 9.0,
            "net_profit_growth_3y": 8.0,
            "roe": 51.8,
            "roce": 63.0,
            "debt_to_equity": 0.1,
            "opm_pct": 26.0,
            "pe_ratio": 16.6,
            "pb_ratio": 7.61,
            "free_cash_flow_cr": 48013.0,
            "promoter_holding_pct": 71.77,
            "promoter_pledge_pct": 0.0,
            "promoter_pledge_total_pct": 0.0,
            "sync_status": "synced",
            "last_synced_at": "2026-12-18T00:00:00Z",
        },
        history_rows=[
            ("profit_loss", "Sales", "Mar 2025", 0, 255324.0),
            ("profit_loss", "Sales", "Mar 2026", 1, 267021.0),
            ("profit_loss", "Net Profit", "Mar 2025", 0, 48797.0),
            ("profit_loss", "Net Profit", "Mar 2026", 1, 49454.0),
            ("profit_loss", "OPM %", "Mar 2026", 1, 27.0),
            ("ratios", "ROCE %", "Mar 2026", 1, 63.0),
            ("cash_flow", "Free Cash Flow", "Mar 2026", 1, 48013.0),
            ("shareholding", "Promoters %", "Sep 2026", 0, 71.77),
        ],
        db_path=db_file,
    )
    db.update_company_fundamentals(
        "INE019A01038",
        {
            "current_price": 980.0,
            "eps": 38.5,
            "revenue_growth_yoy": 14.0,
            "net_profit_growth_yoy": 18.0,
            "roe": 16.2,
            "roce": 14.5,
            "debt_to_equity": 1.05,
            "opm_pct": 16.5,
            "pe_ratio": 25.4,
            "pb_ratio": 2.9,
            "free_cash_flow_cr": 4200.0,
            "promoter_holding_pct": 44.44,
            "promoter_pledge_pct": 12.21,
            "promoter_pledge_total_pct": 5.43,
            "sync_status": "synced",
            "last_synced_at": "2026-12-18T00:00:00Z",
        },
        db_path=db_file,
    )
    return db_file


class DashboardTests(unittest.TestCase):
    def test_parse_number(self) -> None:
        self.assertEqual(pipeline.parse_number("₹ 9,06,331 Cr."), 906331.0)
        self.assertEqual(pipeline.parse_number("63.0 %"), 63.0)
        self.assertEqual(pipeline.parse_number("-124"), -124.0)
        self.assertIsNone(pipeline.parse_number("--"))
        self.assertIsNone(pipeline.parse_number(None))

    def test_multipage_apptest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = _seed_temp_db(Path(tmp))
            orig_db = db.DB_PATH
            db.DB_PATH = db_file
            st.cache_data.clear()
            try:
                at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
                self.assertFalse(at.exception, f"Entrypoint exception: {at.exception}")
                self.assertGreaterEqual(len(at.dataframe), 1)
                self.assertEqual(len(at.dataframe[0].value), 2)

                at.sidebar.number_input(key="scr_roce_min").set_value(50.0).run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.dataframe[0].value), 1)
                self.assertEqual(at.dataframe[0].value.iloc[0]["nse_symbol"], "TCS")

                for page_rel in [
                    "app_pages/company_detail.py",
                    "app_pages/market_overview.py",
                    "app_pages/data_sync.py",
                ]:
                    at.switch_page(page_rel).run()
                    self.assertFalse(at.exception, f"Exception on {page_rel}: {at.exception}")
            finally:
                db.DB_PATH = orig_db
                st.cache_data.clear()


if __name__ == "__main__":
    unittest.main()
