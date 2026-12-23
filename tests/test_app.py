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

import sqlite3

import pandas as pd

import confluence  # noqa: E402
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
                    "app_pages/intraday_confluence.py",
                    "app_pages/company_detail.py",
                    "app_pages/market_overview.py",
                    "app_pages/data_sync.py",
                ]:
                    at.switch_page(page_rel).run()
                    self.assertFalse(at.exception, f"Exception on {page_rel}: {at.exception}")
            finally:
                db.DB_PATH = orig_db
                st.cache_data.clear()

    def test_confluence_indicators_and_position_sizing(self) -> None:
        # Synthetic 5-minute session bars trending upward above VWAP & 15m ORH
        idx = pd.date_range("2026-12-18 09:15", periods=25, freq="5min", tz="Asia/Kolkata")
        prices = [100.0 + i * 0.5 for i in range(25)]
        bars = pd.DataFrame(
            {
                "Open": prices,
                "High": [p + 0.4 for p in prices],
                "Low": [p - 0.3 for p in prices],
                "Close": [p + 0.2 for p in prices],
                "Volume": [10000] * 24 + [30000],
            },
            index=idx,
        )
        sess_df, summary = confluence.compute_session_indicators(bars)
        self.assertEqual(summary["tech_status"], "Live 5m OK")
        self.assertGreater(summary["live_ltp"], summary["vwap"])
        self.assertGreater(summary["ema9"], summary["ema20"])
        self.assertGreater(summary["vol_spike_x"], 2.0)
        self.assertFalse(sess_df.empty)

        plan = confluence.calculate_position_plan(100000.0, 1.0, 200.0, 195.0, 2.0)
        self.assertTrue(plan["valid"])
        self.assertEqual(plan["side"], "LONG")
        self.assertEqual(plan["qty"], 200)
        self.assertEqual(plan["target"], 210.0)
        self.assertEqual(plan["actual_risk"], 1000.0)

    def test_confluence_cross_db_join(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fund_file = _seed_temp_db(tmp_path)
            fii_file = tmp_path / "test_fii.db"
            conn = sqlite3.connect(str(fii_file))
            conn.executescript(
                """
                CREATE TABLE fii_dii_flows (
                    trade_date TEXT, category TEXT, buy_value_cr REAL, sell_value_cr REAL, net_value_cr REAL, fetched_at TEXT
                );
                INSERT INTO fii_dii_flows VALUES
                    ('2026-12-18', 'FII/FPI', 10000, 6000, 4000, '2026-12-18T16:00:00Z'),
                    ('2026-12-18', 'DII', 8000, 7500, 500, '2026-12-18T16:00:00Z');
                CREATE TABLE large_deals (
                    trade_date TEXT, deal_type TEXT, symbol TEXT, security_code TEXT, security_name TEXT,
                    client_name TEXT, buy_sell TEXT, quantity INTEGER, price REAL, value_cr REAL, remarks TEXT, fetched_at TEXT
                );
                INSERT INTO large_deals VALUES
                    ('2026-12-18', 'BULK', 'TCS', '', 'Tata Consultancy Services Limited', 'SBI MUTUAL FUND', 'BUY', 500000, 2480.0, 124.0, '', '2026-12-18T16:00:00Z'),
                    ('2026-12-18', 'BULK', 'JSWSTEEL', '', 'JSW Steel Limited', 'GRAVITON RESEARCH CAPITAL LLP', 'BUY', 100000, 980.0, 9.8, '', '2026-12-18T16:00:00Z'),
                    ('2026-12-18', 'BULK', 'JSWSTEEL', '', 'JSW Steel Limited', 'GRAVITON RESEARCH CAPITAL LLP', 'SELL', 100000, 981.0, 9.81, '', '2026-12-18T16:00:00Z');
                """
            )
            conn.commit()
            conn.close()

            bundle = confluence.build_confluence_dataset(fii_db_path=fii_file, fund_db_path=fund_file)
            self.assertEqual(bundle["macro_summary"]["regime"], "Bullish tailwind")
            cdf = bundle["confluence_df"]
            tcs_row = cdf[cdf["symbol"] == "TCS"].iloc[0]
            jsw_row = cdf[cdf["symbol"] == "JSWSTEEL"].iloc[0]
            self.assertEqual(tcs_row["direction"], "Long bias")
            self.assertGreaterEqual(tcs_row["confluence_score"], 80)
            self.assertEqual(jsw_row["setup_grade"], "Avoid / Trap")

    def test_5y_price_metrics(self) -> None:
        idx = pd.date_range("2021-12-20", periods=1250, freq="B")
        closes = [100.0 * (1.0008 ** i) for i in range(len(idx))]
        hist = pd.DataFrame(
            {
                "Open": closes,
                "High": [c * 1.01 for c in closes],
                "Low": [c * 0.99 for c in closes],
                "Close": closes,
                "Volume": [500000] * len(idx),
            },
            index=idx,
        )
        out_df, meta = confluence.compute_5y_price_metrics(hist, ticker_used="TCS.NS")
        self.assertEqual(meta["status"], "OK")
        self.assertEqual(meta["ticker"], "TCS.NS")
        self.assertGreater(meta["return_total_pct"], 100.0)
        self.assertIsNotNone(meta["cagr_pct"])
        self.assertIn("Strong uptrend", meta["trend_label"])
        self.assertEqual(len(out_df), len(idx))


if __name__ == "__main__":
    unittest.main()
