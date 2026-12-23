"""Unified intraday confluence engine joining FII/DII bulk deals, fundamentals, and 5-min technicals."""

from __future__ import annotations

import os
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import db

BASE_DIR = Path(__file__).resolve().parent

FII_KEYWORDS = (
    "MAURITIUS",
    "SINGAPORE",
    "CAYMAN",
    "LUXEMBOURG",
    "MORGAN STANLEY",
    "GOLDMAN SACHS",
    "CITIGROUP",
    "SOCIETE GENERALE",
    "BNP PARIBAS",
    "MERRILL LYNCH",
    "BOFA",
    "JPMORGAN",
    "JP MORGAN",
    "NOMURA",
    "UBS",
    "FIDELITY",
    "VANGUARD",
    "BLACKROCK",
    "GOVERNMENT PENSION FUND",
    "ABU DHABI INVESTMENT",
    "GIC PRIVATE",
    "TEMASEK",
    "COPTHALL",
    "ELARA INDIA",
    "INTEGRATED CORE",
    "MACQUARIE",
    "HSBC",
    "BARCLAYS",
    "DEUTSCHE BANK",
    "CREDIT SUISSE",
    "FPI",
    "FII",
    "OFFSHORE",
    "GLOBAL MARKETS",
    "FOREIGN",
    "STEADVIEW",
    "AMANSA",
    "INTERNATIONAL FINANCE CORPORATION",
)

DII_KEYWORDS = (
    "MUTUAL FUND",
    "ASSET MANAGEMENT",
    "AMC",
    "INSURANCE",
    "LIFE INSURANCE",
    "LIC",
    "SBI ",
    "HDFC ",
    "ICICI PRUDENTIAL",
    "NIPPON INDIA",
    "KOTAK MAHINDRA",
    "ADITYA BIRLA",
    "AXIS MUTUAL",
    "UTI ",
    "MIRAE ASSET",
    "DSP ",
    "TATA MUTUAL",
    "QUANT MUTUAL",
    "MOTILAL OSWAL",
    "BANDHAN MUTUAL",
    "MAHINDRA MANULIFE",
    "FRANKLIN TEMPLETON",
    "CARNELIAN",
    "PROVIDENT FUND",
    "PENSION FUND",
    "BANK OF INDIA",
    "BANK OF BARODA",
    "STATE BANK OF INDIA",
)

PROP_HFT_KEYWORDS = (
    "GRAVITON",
    "QE SECURITIES",
    "MICROCURVES",
    "IRAGE",
    "NK SECURITIES",
    "J4S FINANCIAL",
    "MARWADI SHARES",
    "ELIXIR WEALTH",
    "ALGOCORE",
    "BLITZQUANT",
    "JUNOMONETA",
    "IMC INDIA",
    "CLT RESEARCH",
    "FIELDKRAFT",
    "AKKAR GROWELL",
)

GROUP_FII = "Likely FII / FPI"
GROUP_DII = "Likely DII (MF/Ins/Bank)"
GROUP_PROP = "Prop / HFT Desk"
GROUP_OTHER = "Other / HNI / Corp"

BIAS_BULLISH = "Bullish Flow"
BIAS_BEARISH = "Bearish Flow"
BIAS_MIXED_INST_BUY = "Mixed (Inst. Buy)"
BIAS_MIXED_INST_SELL = "Mixed (Inst. Sell)"
BIAS_CHURN = "Two-Way / Churn"
BIAS_NEUTRAL = "Neutral"


def find_fii_dii_db_path(override_path: str | Path | None = None) -> Path | None:
    """Locate the companion FII/DII bulk-deals SQLite database."""
    candidates: list[Path] = []
    if override_path:
        candidates.append(Path(override_path))
    env_val = os.environ.get("FII_DII_DB_PATH", "").strip()
    if env_val:
        candidates.append(Path(env_val))

    candidates.extend(
        [
            BASE_DIR.parent.parent / "nse-fii-dii-dashboard" / "data" / "nse_dashboard.db",
            BASE_DIR.parent / "nse-fii-dii-dashboard" / "data" / "nse_dashboard.db",
            BASE_DIR / "data" / "nse_dashboard.db",
        ]
    )
    for path in candidates:
        if path.exists() and path.is_file():
            return path

    # Cloud fallback: unpack bundled compressed snapshot data/nse_dashboard.db.gz
    bundled_target = BASE_DIR / "data" / "nse_dashboard.db"
    if bundled_target.with_suffix(bundled_target.suffix + ".gz").exists():
        db.ensure_db_unpacked(bundled_target)
        if bundled_target.exists() and bundled_target.is_file():
            return bundled_target
    return None


def _norm_name(text: object) -> str:
    s = str(text or "").upper()
    s = re.sub(r"\b(LIMITED|LTD|INDIA|PRIVATE|PVT|EQ|NEW|RS|FV)\b", "", s)
    return re.sub(r"[^A-Z0-9]", "", s)


def classify_investor(client_name: str) -> str:
    """Classify a bulk/block deal client into FII, DII, Prop/HFT, or Other."""
    upper = f" {str(client_name or '').upper()} "
    if any(kw in upper for kw in PROP_HFT_KEYWORDS):
        return GROUP_PROP
    if any(kw in upper for kw in DII_KEYWORDS) and "MAURITIUS" not in upper and "SINGAPORE" not in upper:
        return GROUP_DII
    if any(kw in upper for kw in FII_KEYWORDS):
        return GROUP_FII
    return GROUP_OTHER


def classify_flow_bias(
    gross_value_cr: float,
    net_value_cr: float,
    fii_net_cr: float,
    dii_net_cr: float,
    imbalance_threshold: float = 0.25,
) -> tuple[str, float]:
    """Classify stock-level bulk/block deal flow bias from net-to-gross imbalance."""
    if gross_value_cr <= 0:
        return BIAS_NEUTRAL, 0.0

    net_ratio = net_value_cr / gross_value_cr
    net_pct = round(net_ratio * 100.0, 1)

    if abs(net_ratio) >= imbalance_threshold:
        return (BIAS_BULLISH if net_value_cr > 0 else BIAS_BEARISH), net_pct

    inst_net = fii_net_cr + dii_net_cr
    if abs(inst_net) / gross_value_cr >= imbalance_threshold:
        return (BIAS_MIXED_INST_BUY if inst_net > 0 else BIAS_MIXED_INST_SELL), net_pct

    return BIAS_CHURN, net_pct


def load_fii_dii_summary(fii_db_path: Path | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load daily FII/FPI vs DII cash flows and compute macro regime summary."""
    empty_summary: dict[str, Any] = {
        "days": 0,
        "date_from": None,
        "date_to": None,
        "fii_total_cr": 0.0,
        "dii_total_cr": 0.0,
        "combined_total_cr": 0.0,
        "latest_fii_cr": 0.0,
        "latest_dii_cr": 0.0,
        "regime": "Unavailable",
        "guidance": "Connect nse_dashboard.db to inspect daily FII/DII cash-market flows.",
    }
    if not fii_db_path or not fii_db_path.exists():
        return pd.DataFrame(), empty_summary

    conn = sqlite3.connect(str(fii_db_path), timeout=15.0)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "fii_dii_flows" not in tables:
            return pd.DataFrame(), empty_summary
        flows = pd.read_sql_query(
            "SELECT trade_date, category, buy_value_cr, sell_value_cr, net_value_cr FROM fii_dii_flows ORDER BY trade_date ASC",
            conn,
        )
    finally:
        conn.close()

    if flows.empty:
        return pd.DataFrame(), empty_summary

    piv = (
        flows.pivot_table(
            index="trade_date",
            columns="category",
            values="net_value_cr",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
        .sort_values("trade_date")
    )
    if "FII/FPI" not in piv.columns:
        piv["FII/FPI"] = 0.0
    if "DII" not in piv.columns:
        piv["DII"] = 0.0
    piv["Combined Net"] = (piv["FII/FPI"] + piv["DII"]).round(2)
    piv["FII/FPI"] = piv["FII/FPI"].round(2)
    piv["DII"] = piv["DII"].round(2)

    fii_tot = round(float(piv["FII/FPI"].sum()), 2)
    dii_tot = round(float(piv["DII"].sum()), 2)
    comb_tot = round(float(piv["Combined Net"].sum()), 2)
    latest = piv.iloc[-1]

    if comb_tot >= 1000 and fii_tot > 0:
        regime = "Bullish tailwind"
        guidance = "FIIs are net buyers. Favor long pullbacks to live VWAP / 20 EMA over counter-trend shorts."
    elif comb_tot <= -1000 and fii_tot < 0:
        regime = "Bearish headwind"
        guidance = "Heavy institutional selling. Be selective on longs; favor breakdown shorts below VWAP."
    elif comb_tot > 0:
        regime = "DII-supported"
        guidance = "Domestic flows are absorbing supply. Focus on sector leaders with clean institutional buying."
    else:
        regime = "Mixed / choppy"
        guidance = "Institutional flows are mixed. Reduce position size and wait for clean breakout volume."

    summary = {
        "days": int(len(piv)),
        "date_from": str(piv["trade_date"].min()),
        "date_to": str(piv["trade_date"].max()),
        "fii_total_cr": fii_tot,
        "dii_total_cr": dii_tot,
        "combined_total_cr": comb_tot,
        "latest_fii_cr": round(float(latest["FII/FPI"]), 2),
        "latest_dii_cr": round(float(latest["DII"]), 2),
        "regime": regime,
        "guidance": guidance,
    }
    return piv, summary


def _load_quarterly_inst_changes(fund_db_path: Path | None = None) -> pd.DataFrame:
    """Compute latest FII% and DII% and QoQ delta from fundamentals.db financial_history."""
    with db.db_session(fund_db_path) as conn:
        shp = pd.read_sql_query(
            """
            SELECT company_key, metric, period, period_order, value
            FROM financial_history
            WHERE metric IN ('FIIs %', 'DIIs %')
            ORDER BY company_key, metric, period_order
            """,
            conn,
        )
    if shp.empty:
        return pd.DataFrame(columns=["company_key", "fii_hold_pct", "fii_qoq", "dii_hold_pct", "dii_qoq"])

    records: list[dict[str, Any]] = []
    for (ck, metric), grp in shp.groupby(["company_key", "metric"], sort=False):
        g = grp.sort_values("period_order")
        latest = g.iloc[-1]["value"]
        prev = g.iloc[-2]["value"] if len(g) >= 2 else None
        qoq = (float(latest) - float(prev)) if (pd.notna(latest) and pd.notna(prev)) else None
        records.append({"company_key": ck, "metric": metric, "latest": latest, "qoq": qoq})

    tmp = pd.DataFrame(records)
    fii = tmp[tmp["metric"] == "FIIs %"][["company_key", "latest", "qoq"]].rename(
        columns={"latest": "fii_hold_pct", "qoq": "fii_qoq"}
    )
    dii = tmp[tmp["metric"] == "DIIs %"][["company_key", "latest", "qoq"]].rename(
        columns={"latest": "dii_hold_pct", "qoq": "dii_qoq"}
    )
    return fii.merge(dii, on="company_key", how="outer")


def _load_recent_pledge_map(fii_db_path: Path | None) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Load NSE & BSE recent promoter pledges/unpledges keyed by ISIN."""
    if not fii_db_path or not fii_db_path.exists():
        return {}, pd.DataFrame()

    conn = sqlite3.connect(str(fii_db_path), timeout=15.0)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        frames: list[pd.DataFrame] = []
        if "nse_promoter_pledges" in tables:
            df_n = pd.read_sql_query("SELECT 'NSE' AS exchange, * FROM nse_promoter_pledges", conn)
            if not df_n.empty:
                frames.append(df_n)
        if "promoter_pledges" in tables:
            df_b = pd.read_sql_query("SELECT 'BSE' AS exchange, * FROM promoter_pledges", conn)
            if not df_b.empty:
                frames.append(df_b)
    finally:
        conn.close()

    if not frames:
        return {}, pd.DataFrame()

    pl = pd.concat(frames, ignore_index=True)
    pl["isin_clean"] = pl["isin"].fillna("").astype(str).str.strip().str.upper()
    pl = pl.sort_values(["trans_date", "pct_equity"], ascending=[False, False])

    pledge_by_isin: dict[str, dict[str, Any]] = {}
    for isin_val, grp in pl[pl["isin_clean"] != ""].groupby("isin_clean", sort=False):
        actions = grp["action_type"].value_counts().to_dict()
        has_invocation = "Invocation" in actions
        has_pledge = "Pledge" in actions
        has_unpledge = "Unpledge" in actions
        latest = grp.iloc[0]
        total_pct = round(float(grp["pct_equity"].fillna(0).sum()), 2)
        if has_invocation:
            flag = f"Invocation ({latest['trans_date']})"
            severity = "critical"
        elif has_pledge and not has_unpledge:
            flag = f"Fresh pledge {total_pct:.2f}% ({latest['trans_date']})"
            severity = "warn"
        elif has_unpledge and not has_pledge:
            flag = f"Unpledge {total_pct:.2f}% ({latest['trans_date']})"
            severity = "positive"
        else:
            flag = f"{latest['action_type']} {float(latest['pct_equity']):.2f}% ({latest['trans_date']})"
            severity = "warn" if latest["action_type"] in ("Pledge", "Invocation") else "neutral"
        pledge_by_isin[isin_val] = {
            "flag": flag,
            "severity": severity,
            "post_pledge_pct": float(latest["post_pledge_pct"]) if pd.notna(latest["post_pledge_pct"]) else None,
            "trans_date": str(latest["trans_date"]),
        }
    return pledge_by_isin, pl


def _summarize_deals_for_exchange(deals_df: pd.DataFrame, exchange: str) -> pd.DataFrame:
    if deals_df.empty:
        return pd.DataFrame()

    df = deals_df.copy()
    df["investor_group"] = df["client_name"].map(classify_investor)
    sign = df["buy_sell"].map(lambda s: 1 if str(s).upper() == "BUY" else (-1 if str(s).upper() == "SELL" else 0))
    df["signed_value_cr"] = df["value_cr"] * sign
    df["buy_value_cr"] = np.where(df["buy_sell"].str.upper() == "BUY", df["value_cr"], 0.0)
    df["sell_value_cr"] = np.where(df["buy_sell"].str.upper() == "SELL", df["value_cr"], 0.0)
    df["fii_net_cr"] = np.where(df["investor_group"] == GROUP_FII, df["signed_value_cr"], 0.0)
    df["dii_net_cr"] = np.where(df["investor_group"] == GROUP_DII, df["signed_value_cr"], 0.0)
    df["prop_gross_cr"] = np.where(df["investor_group"] == GROUP_PROP, df["value_cr"], 0.0)

    buy_vwap_map: dict[str, float] = {}
    sell_vwap_map: dict[str, float] = {}
    for sym, grp in df[df["buy_sell"].str.upper() == "BUY"].groupby("symbol"):
        q = float(grp["quantity"].sum())
        v = float(grp["value_cr"].sum())
        if q > 0 and v > 0:
            buy_vwap_map[str(sym)] = round((v * 1e7) / q, 2)
    for sym, grp in df[df["buy_sell"].str.upper() == "SELL"].groupby("symbol"):
        q = float(grp["quantity"].sum())
        v = float(grp["value_cr"].sum())
        if q > 0 and v > 0:
            sell_vwap_map[str(sym)] = round((v * 1e7) / q, 2)

    def _top_clients(series: pd.Series) -> str:
        uniq = list(dict.fromkeys(str(x).strip() for x in series if str(x).strip()))
        return ", ".join(uniq[:3])

    grouped = (
        df.groupby("symbol", as_index=False)
        .agg(
            security_code=("security_code", "first") if "security_code" in df.columns else ("symbol", lambda _: ""),
            security_name=("security_name", "first"),
            deal_count=("symbol", "count"),
            buy_value_cr=("buy_value_cr", "sum"),
            sell_value_cr=("sell_value_cr", "sum"),
            gross_value_cr=("value_cr", "sum"),
            net_value_cr=("signed_value_cr", "sum"),
            fii_net_cr=("fii_net_cr", "sum"),
            dii_net_cr=("dii_net_cr", "sum"),
            prop_gross_cr=("prop_gross_cr", "sum"),
            last_trade_date=("trade_date", "max"),
            top_clients=("client_name", _top_clients),
        )
        .reset_index(drop=True)
    )
    grouped["exchange"] = exchange
    grouped["inst_net_cr"] = (grouped["fii_net_cr"] + grouped["dii_net_cr"]).round(2)
    grouped["prop_share_pct"] = np.where(
        grouped["gross_value_cr"] > 0,
        (grouped["prop_gross_cr"] / grouped["gross_value_cr"] * 100.0).round(1),
        0.0,
    )
    grouped["buy_vwap"] = grouped["symbol"].map(buy_vwap_map)
    grouped["sell_vwap"] = grouped["symbol"].map(sell_vwap_map)

    biases = grouped.apply(
        lambda r: classify_flow_bias(
            float(r["gross_value_cr"]),
            float(r["net_value_cr"]),
            float(r["fii_net_cr"]),
            float(r["dii_net_cr"]),
        ),
        axis=1,
    )
    grouped["flow_bias"] = [b[0] for b in biases]
    grouped["net_imbalance_pct"] = [b[1] for b in biases]
    return grouped


def _score_confluence_row(row: dict[str, Any]) -> tuple[int, str, str, list[str]]:
    """Compute a transparent 0-100 confluence score, directional bias, grade, and risk flags."""
    flags: list[str] = []
    flow_bias = str(row.get("flow_bias") or "")
    inst_net = float(row.get("inst_net_cr") or 0.0)
    net_val = float(row.get("net_value_cr") or 0.0)
    prop_share = float(row.get("prop_share_pct") or 0.0)
    mcap = row.get("market_cap_cr")
    roe = row.get("roe")
    roce = row.get("roce")
    rev_g = row.get("revenue_growth_yoy")
    pat_g = row.get("net_profit_growth_yoy")
    de = row.get("debt_to_equity")
    pledge = row.get("promoter_pledge_pct")
    vs_vwap = row.get("cmp_vs_buy_vwap_pct")
    pct_52w = row.get("pct_from_52w_high")
    pledge_sev = str(row.get("recent_pledge_severity") or "none")
    sector = str(row.get("sector") or "").lower()
    is_financial = any(k in sector for k in ("bank", "finance", "financial", "nbfc", "capital market", "insurance"))

    # Direction
    if flow_bias in (BIAS_BULLISH, BIAS_MIXED_INST_BUY):
        direction = "Long bias"
    elif flow_bias in (BIAS_BEARISH, BIAS_MIXED_INST_SELL):
        direction = "Short bias"
    elif flow_bias == "Quality Momentum":
        direction = "Long bias"
    else:
        direction = "Avoid (Churn)"

    score = 30

    # 1. Institutional Flow (up to +30 / -25)
    if flow_bias == BIAS_BULLISH and inst_net >= 50:
        score += 28
    elif flow_bias == BIAS_MIXED_INST_BUY and inst_net >= 50:
        score += 24
    elif flow_bias in (BIAS_BULLISH, BIAS_MIXED_INST_BUY) and inst_net > 0:
        score += 18
    elif flow_bias == BIAS_BULLISH:
        score += 8
        flags.append("Non-institutional bulk buyer")
    elif flow_bias in (BIAS_BEARISH, BIAS_MIXED_INST_SELL) and inst_net <= -50:
        score += 26  # Strong short-bias signal
    elif flow_bias in (BIAS_BEARISH, BIAS_MIXED_INST_SELL):
        score += 14
    elif flow_bias == "Quality Momentum":
        score += 18
    else:
        score -= 20
        flags.append("Two-way / churn noise")

    if prop_share >= 40:
        score -= 14
        flags.append(f"Prop/HFT heavy ({prop_share:.0f}%)")

    # 2. Liquidity / Market Cap (up to +12 / -20)
    if pd.notna(mcap):
        mcap_f = float(mcap)
        if mcap_f >= 10000:
            score += 12
        elif mcap_f >= 3000:
            score += 8
        elif mcap_f >= 1000:
            score += 3
        else:
            score -= 15
            flags.append("Low liquidity (<₹1,000 Cr)")
    else:
        score -= 10
        flags.append("Unmatched fundamentals")

    # 3. Fundamental Quality (applies positively for Longs; weak fundamentals reinforce Shorts)
    if direction == "Long bias":
        if pd.notna(roe):
            if float(roe) >= 15:
                score += 8
            elif float(roe) < 0:
                score -= 22
                flags.append(f"Loss-making (ROE {float(roe):.1f}%)")
            elif float(roe) < 10:
                score -= 5
                flags.append(f"Weak ROE ({float(roe):.1f}%)")
        if pd.notna(roce) and float(roce) >= 15:
            score += 6
        if pd.notna(rev_g) and float(rev_g) >= 15:
            score += 5
        if pd.notna(pat_g):
            if float(pat_g) >= 20:
                score += 6
            elif float(pat_g) < -20:
                score -= 10
                flags.append(f"PAT shrinking ({float(pat_g):.0f}%)")
        if pd.notna(de) and float(de) > 1.5 and not is_financial:
            score -= 10
            flags.append(f"High debt (D/E {float(de):.2f})")

        # Entry price proximity to Institutional Buy VWAP
        if pd.notna(vs_vwap):
            vv = float(vs_vwap)
            if -1.0 <= vv <= 4.5:
                score += 8
            elif vv > 10.0:
                score -= 8
                flags.append(f"Extended +{vv:.1f}% vs Deal VWAP")
            elif vv < -5.0:
                score -= 6
                flags.append(f"Below Deal VWAP ({vv:.1f}%)")
    elif direction == "Short bias":
        # Expensive or weak fundamentals add conviction to bearish institutional flow
        if pd.notna(roe) and float(roe) < 10:
            score += 8
        pe = row.get("pe_ratio")
        if pd.notna(pe) and float(pe) > 80:
            score += 6
            flags.append(f"Rich valuation (P/E {float(pe):.0f}x)")

    # 4. Pledge risk
    if pd.notna(pledge) and float(pledge) >= 10:
        score -= 12 if direction == "Long bias" else -4
        flags.append(f"Promoter pledge {float(pledge):.1f}%")
    if pledge_sev == "critical":
        score -= 20 if direction == "Long bias" else -6
        flags.append("Recent pledge invocation")
    elif pledge_sev == "warn":
        score -= 10 if direction == "Long bias" else -4
        flags.append("Fresh promoter pledge")
    elif pledge_sev == "positive" and direction == "Long bias":
        score += 4

    # 5. Quarterly FII/DII QoQ alignment
    fii_qoq = row.get("fii_qoq")
    dii_qoq = row.get("dii_qoq")
    if direction == "Long bias" and (
        (pd.notna(fii_qoq) and float(fii_qoq) > 0.5) or (pd.notna(dii_qoq) and float(dii_qoq) > 0.5)
    ):
        score += 4

    # 52W proximity
    if direction == "Long bias" and pd.notna(pct_52w) and float(pct_52w) <= -35:
        score -= 8
        flags.append(f"Deep drawdown ({float(pct_52w):.0f}% off 52W Hi)")

    score = int(max(0, min(100, round(score))))

    if direction == "Avoid (Churn)" or (direction == "Long bias" and any("Loss-making" in f for f in flags)):
        grade = "Avoid / Trap"
    elif score >= 80:
        grade = "A+ High Confluence"
    elif score >= 68:
        grade = "A Strong Setup"
    elif score >= 55:
        grade = "B Watchlist"
    else:
        grade = "C Low Conviction"

    return score, direction, grade, flags


def build_confluence_dataset(
    fii_db_path: Path | None = None,
    fund_db_path: Path | None = None,
) -> dict[str, Any]:
    """Cross-join FII/DII bulk deals, promoter pledges, and company fundamentals."""
    resolved_fii = fii_db_path or find_fii_dii_db_path()
    flows_df, macro_summary = load_fii_dii_summary(resolved_fii)

    fund_df = db.load_companies_df(fund_db_path)
    qoq_df = _load_quarterly_inst_changes(fund_db_path)
    if not fund_df.empty and not qoq_df.empty:
        fund_df = fund_df.merge(qoq_df, on="company_key", how="left")
    else:
        for col in ("fii_hold_pct", "fii_qoq", "dii_hold_pct", "dii_qoq"):
            if col not in fund_df.columns:
                fund_df[col] = np.nan

    if not fund_df.empty:
        fund_df["pct_from_52w_high"] = np.where(
            fund_df["high_52w"].notna() & (fund_df["high_52w"] > 0) & fund_df["current_price"].notna(),
            ((fund_df["current_price"] - fund_df["high_52w"]) / fund_df["high_52w"] * 100.0).round(1),
            np.nan,
        )
        fund_df["_norm_name"] = fund_df["company_name"].map(_norm_name)

    pledge_map, pledges_raw = _load_recent_pledge_map(resolved_fii)

    # Lookup dictionaries for fast matching
    by_nse: dict[str, dict[str, Any]] = {}
    by_bse_code: dict[str, dict[str, Any]] = {}
    by_bse_id: dict[str, dict[str, Any]] = {}
    by_norm: dict[str, dict[str, Any]] = {}
    if not fund_df.empty:
        for rec in fund_df.to_dict(orient="records"):
            nse_s = str(rec.get("nse_symbol") or "").strip().upper()
            bse_c = str(rec.get("bse_code") or "").strip().upper()
            bse_i = str(rec.get("bse_id") or "").strip().upper()
            nn = str(rec.get("_norm_name") or "")
            if nse_s and nse_s not in by_nse:
                by_nse[nse_s] = rec
            if bse_c and bse_c not in by_bse_code:
                by_bse_code[bse_c] = rec
            if bse_i and bse_i not in by_bse_id:
                by_bse_id[bse_i] = rec
            if nn and nn not in by_norm:
                by_norm[nn] = rec

    deal_frames: list[pd.DataFrame] = []
    deal_dates: list[str] = []
    if resolved_fii and resolved_fii.exists():
        conn = sqlite3.connect(str(resolved_fii), timeout=15.0)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "large_deals" in tables:
                d_nse = pd.read_sql_query("SELECT * FROM large_deals", conn)
                if not d_nse.empty:
                    deal_dates.extend(d_nse["trade_date"].dropna().astype(str).tolist())
                    deal_frames.append(_summarize_deals_for_exchange(d_nse, "NSE"))
            if "bse_large_deals" in tables:
                d_bse = pd.read_sql_query("SELECT * FROM bse_large_deals", conn)
                if not d_bse.empty:
                    deal_dates.extend(d_bse["trade_date"].dropna().astype(str).tolist())
                    deal_frames.append(_summarize_deals_for_exchange(d_bse, "BSE"))
        finally:
            conn.close()

    rows: list[dict[str, Any]] = []
    seen_company_keys: set[str] = set()

    if deal_frames:
        all_deals = pd.concat(deal_frames, ignore_index=True)
        for rec in all_deals.to_dict(orient="records"):
            sym = str(rec["symbol"]).strip().upper()
            sc = str(rec.get("security_code") or "").strip().upper()
            sn = str(rec.get("security_name") or "")
            f = (
                by_nse.get(sym)
                or (by_bse_code.get(sc) if sc else None)
                or by_bse_id.get(sym)
                or by_bse_code.get(sym)
                or by_norm.get(_norm_name(sn))
            )
            isin = str(f.get("isin") or "").strip().upper() if f else ""
            pledge_info = pledge_map.get(isin, {})
            cmp_val = f.get("current_price") if f else None
            b_vwap = rec.get("buy_vwap")
            vs_vwap = (
                round((float(cmp_val) - float(b_vwap)) / float(b_vwap) * 100.0, 1)
                if (cmp_val is not None and pd.notna(cmp_val) and b_vwap and float(b_vwap) > 0)
                else None
            )
            nse_sym = str(f.get("nse_symbol") or "").strip().upper() if f else (sym if rec["exchange"] == "NSE" else "")
            bse_code = str(f.get("bse_code") or "").strip() if f else sc
            yf_ticker = f"{nse_sym}.NS" if nse_sym else (f"{bse_code}.BO" if bse_code else f"{sym}.NS")

            merged: dict[str, Any] = {
                "source_pool": "Bulk / Block Deal",
                "exchange": rec["exchange"],
                "symbol": nse_sym or sym,
                "yf_ticker": yf_ticker,
                "company_key": f.get("company_key") if f else sym,
                "company_name": f.get("company_name") if f else sn,
                "sector": f.get("sector") if f else "—",
                "last_deal_date": str(rec["last_trade_date"]),
                "flow_bias": rec["flow_bias"],
                "gross_value_cr": round(float(rec["gross_value_cr"]), 2),
                "net_value_cr": round(float(rec["net_value_cr"]), 2),
                "inst_net_cr": round(float(rec["inst_net_cr"]), 2),
                "fii_net_cr": round(float(rec["fii_net_cr"]), 2),
                "dii_net_cr": round(float(rec["dii_net_cr"]), 2),
                "prop_share_pct": float(rec["prop_share_pct"]),
                "buy_vwap": b_vwap,
                "sell_vwap": rec.get("sell_vwap"),
                "current_price": cmp_val,
                "cmp_vs_buy_vwap_pct": vs_vwap,
                "market_cap_cr": f.get("market_cap_cr") if f else None,
                "pct_from_52w_high": f.get("pct_from_52w_high") if f else None,
                "roe": f.get("roe") if f else None,
                "roce": f.get("roce") if f else None,
                "revenue_growth_yoy": f.get("revenue_growth_yoy") if f else None,
                "net_profit_growth_yoy": f.get("net_profit_growth_yoy") if f else None,
                "debt_to_equity": f.get("debt_to_equity") if f else None,
                "pe_ratio": f.get("pe_ratio") if f else None,
                "promoter_pledge_pct": f.get("promoter_pledge_pct") if f else None,
                "fii_qoq": f.get("fii_qoq") if f else None,
                "dii_qoq": f.get("dii_qoq") if f else None,
                "recent_pledge_flag": pledge_info.get("flag", "None (7d)"),
                "recent_pledge_severity": pledge_info.get("severity", "none"),
                "top_clients": rec["top_clients"],
            }
            score, direction, grade, flags = _score_confluence_row(merged)
            merged["confluence_score"] = score
            merged["direction"] = direction
            merged["setup_grade"] = grade
            merged["risk_flags"] = " · ".join(flags) if flags else "Clean"
            rows.append(merged)
            if f and f.get("company_key"):
                seen_company_keys.add(str(f["company_key"]))

    # Companion pool: Quality liquid NSE stocks near 52W highs (from fundamentals.db)
    if not fund_df.empty:
        qm = fund_df[
            (fund_df["sync_status"] == "synced")
            & fund_df["nse_symbol"].notna()
            & (fund_df["nse_symbol"] != "")
            & (fund_df["market_cap_cr"].fillna(0) >= 5000)
            & (fund_df["roe"].fillna(-999) >= 15)
            & (fund_df["roce"].fillna(-999) >= 15)
            & (fund_df["revenue_growth_yoy"].fillna(-999) >= 12)
            & (fund_df["net_profit_growth_yoy"].fillna(-999) >= 15)
            & (fund_df["promoter_pledge_pct"].fillna(0) <= 5)
            & (fund_df["pct_from_52w_high"].fillna(-999) >= -6.0)
            & (~fund_df["company_key"].isin(seen_company_keys))
        ].sort_values(["pct_from_52w_high", "net_profit_growth_yoy"], ascending=[False, False])

        for rec in qm.head(25).to_dict(orient="records"):
            isin = str(rec.get("isin") or "").strip().upper()
            pledge_info = pledge_map.get(isin, {})
            nse_sym = str(rec["nse_symbol"]).strip().upper()
            merged = {
                "source_pool": "Quality Momentum (52W Hi)",
                "exchange": "NSE",
                "symbol": nse_sym,
                "yf_ticker": f"{nse_sym}.NS",
                "company_key": rec["company_key"],
                "company_name": rec["company_name"],
                "sector": rec.get("sector") or "—",
                "last_deal_date": "—",
                "flow_bias": "Quality Momentum",
                "gross_value_cr": 0.0,
                "net_value_cr": 0.0,
                "inst_net_cr": 0.0,
                "fii_net_cr": 0.0,
                "dii_net_cr": 0.0,
                "prop_share_pct": 0.0,
                "buy_vwap": None,
                "sell_vwap": None,
                "current_price": rec.get("current_price"),
                "cmp_vs_buy_vwap_pct": None,
                "market_cap_cr": rec.get("market_cap_cr"),
                "pct_from_52w_high": rec.get("pct_from_52w_high"),
                "roe": rec.get("roe"),
                "roce": rec.get("roce"),
                "revenue_growth_yoy": rec.get("revenue_growth_yoy"),
                "net_profit_growth_yoy": rec.get("net_profit_growth_yoy"),
                "debt_to_equity": rec.get("debt_to_equity"),
                "pe_ratio": rec.get("pe_ratio"),
                "promoter_pledge_pct": rec.get("promoter_pledge_pct"),
                "fii_qoq": rec.get("fii_qoq"),
                "dii_qoq": rec.get("dii_qoq"),
                "recent_pledge_flag": pledge_info.get("flag", "None (7d)"),
                "recent_pledge_severity": pledge_info.get("severity", "none"),
                "top_clients": "Quarterly FII/DII + 52W High screen",
            }
            score, direction, grade, flags = _score_confluence_row(merged)
            merged["confluence_score"] = score
            merged["direction"] = direction
            merged["setup_grade"] = grade
            merged["risk_flags"] = " · ".join(flags) if flags else "Clean"
            rows.append(merged)

    confluence_df = pd.DataFrame(rows)
    if not confluence_df.empty:
        confluence_df = confluence_df.sort_values(
            ["confluence_score", "inst_net_cr", "market_cap_cr"],
            ascending=[False, False, False],
        ).reset_index(drop=True)

    # Enriched pledge alerts table (liquid stocks >= ₹1,000 Cr)
    pledge_alerts_df = pd.DataFrame()
    if not pledges_raw.empty and not fund_df.empty:
        pj = pledges_raw.merge(
            fund_df[["isin", "nse_symbol", "market_cap_cr", "current_price", "pct_from_52w_high", "roe"]],
            on="isin",
            how="left",
        )
        pj = pj[pj["market_cap_cr"].fillna(0) >= 1000].copy()
        if not pj.empty:
            pledge_alerts_df = (
                pj.groupby(["trans_date", "exchange", "nse_symbol", "company_name", "action_type"], as_index=False)
                .agg(
                    disclosures=("record_id", "count"),
                    total_pct_equity=("pct_equity", "sum"),
                    post_pledge_pct=("post_pledge_pct", "max"),
                    market_cap_cr=("market_cap_cr", "first"),
                    current_price=("current_price", "first"),
                    pct_from_52w_high=("pct_from_52w_high", "first"),
                    roe=("roe", "first"),
                )
                .sort_values(["trans_date", "total_pct_equity"], ascending=[False, False])
                .reset_index(drop=True)
            )
            pledge_alerts_df["total_pct_equity"] = pledge_alerts_df["total_pct_equity"].round(2)

    return {
        "fii_db_path": str(resolved_fii) if resolved_fii else None,
        "flows_df": flows_df,
        "macro_summary": macro_summary,
        "deal_date_from": min(deal_dates) if deal_dates else None,
        "deal_date_to": max(deal_dates) if deal_dates else None,
        "confluence_df": confluence_df,
        "pledge_alerts_df": pledge_alerts_df,
    }


def compute_session_indicators(bars_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute intraday VWAP, 9 EMA, 20 EMA, RSI(14), Volume Ratio, and 15m ORB on 5-min bars."""
    if bars_df is None or bars_df.empty:
        return pd.DataFrame(), {"tech_status": "No 5m data"}

    df = bars_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.rename(columns={c: str(c).strip().title() for c in df.columns})
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(set(df.columns)):
        return pd.DataFrame(), {"tech_status": "Incomplete OHLCV"}

    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.empty:
        return pd.DataFrame(), {"tech_status": "No valid bars"}

    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("Asia/Kolkata")
    else:
        idx = idx.tz_convert("Asia/Kolkata")
    df.index = idx
    df["trade_date"] = df.index.date

    # Compute EMAs & RSI across multi-day 5m series so indicators are warmed up at 09:15 IST
    close = df["Close"].astype(float)
    df["ema9"] = close.ewm(span=9, adjust=False).mean()
    df["ema20"] = close.ewm(span=20, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    df["vol_avg20"] = df["Volume"].astype(float).rolling(20, min_periods=5).mean()
    df["vol_ratio"] = np.where(df["vol_avg20"] > 0, df["Volume"] / df["vol_avg20"], np.nan)

    # Isolate latest trading session for true intraday VWAP & 15-min Opening Range
    latest_date = df["trade_date"].max()
    sess = df[df["trade_date"] == latest_date].copy()
    if sess.empty:
        return pd.DataFrame(), {"tech_status": "No session bars"}

    tp = (sess["High"] + sess["Low"] + sess["Close"]) / 3.0
    cum_vol = sess["Volume"].astype(float).cumsum()
    cum_tpv = (tp * sess["Volume"].astype(float)).cumsum()
    sess["vwap"] = np.where(cum_vol > 0, cum_tpv / cum_vol, sess["Close"])

    # First 3 five-minute candles = 15-min Opening Range (09:15–09:30 IST)
    orb_slice = sess.iloc[:3]
    orh = float(orb_slice["High"].max())
    orl = float(orb_slice["Low"].min())

    last = sess.iloc[-1]
    ltp = float(last["Close"])
    vwap_val = float(last["vwap"])
    ema9_val = float(last["ema9"])
    ema20_val = float(last["ema20"])
    rsi_val = float(last["rsi14"])
    vol_ratio = float(last["vol_ratio"]) if pd.notna(last["vol_ratio"]) else 1.0
    # Use last 3 bars max volume ratio so a spike 1-2 candles ago still shows up
    recent_vol_spike = float(sess["vol_ratio"].tail(3).max()) if sess["vol_ratio"].tail(3).notna().any() else vol_ratio

    above_vwap = ltp > vwap_val
    ema_bull = ema9_val > ema20_val and ltp > ema20_val
    ema_bear = ema9_val < ema20_val and ltp < ema20_val
    dist_vwap_pct = ((ltp - vwap_val) / vwap_val * 100.0) if vwap_val > 0 else 0.0

    if above_vwap and ema_bull and 50 <= rsi_val <= 74:
        if ltp > orh:
            signal = "Bullish ORB + VWAP"
        elif abs(dist_vwap_pct) <= 0.6:
            signal = "Bullish VWAP pullback"
        else:
            signal = "Bullish aligned"
    elif above_vwap and rsi_val > 74:
        signal = "Overbought (wait pullback)"
    elif (not above_vwap) and ema_bear and 26 <= rsi_val <= 50:
        if ltp < orl:
            signal = "Bearish ORB breakdown"
        else:
            signal = "Bearish aligned"
    elif (not above_vwap) and rsi_val < 26:
        signal = "Oversold (bounce risk)"
    else:
        signal = "Neutral / choppy"

    # Reference swing low/high from last 6 candles (30 mins) for educational SL/Target framing
    recent_low = float(sess["Low"].tail(6).min())
    recent_high = float(sess["High"].tail(6).max())

    sess_out = sess.reset_index().rename(columns={sess.index.name or "index": "timestamp"})
    if "timestamp" not in sess_out.columns:
        sess_out = sess_out.rename(columns={sess_out.columns[0]: "timestamp"})
    sess_out["time_label"] = pd.to_datetime(sess_out["timestamp"]).dt.strftime("%H:%M")

    summary = {
        "tech_status": "Live 5m OK",
        "session_date": str(latest_date),
        "last_bar_ist": str(sess_out["time_label"].iloc[-1]),
        "live_ltp": round(ltp, 2),
        "vwap": round(vwap_val, 2),
        "vs_vwap_pct": round(dist_vwap_pct, 2),
        "ema9": round(ema9_val, 2),
        "ema20": round(ema20_val, 2),
        "rsi14": round(rsi_val, 1),
        "vol_spike_x": round(recent_vol_spike, 2),
        "orh_15m": round(orh, 2),
        "orl_15m": round(orl, 2),
        "swing_low_30m": round(recent_low, 2),
        "swing_high_30m": round(recent_high, 2),
        "intraday_signal": signal,
    }
    return sess_out, summary


def fetch_intraday_indicators(yf_ticker: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch 5-minute intraday candles from Yahoo Finance and compute indicators."""
    try:
        import yfinance as yf

        tk = yf.Ticker(yf_ticker)
        hist = tk.history(period="5d", interval="5m", auto_adjust=False)
        if hist is None or hist.empty:
            return pd.DataFrame(), {"tech_status": "No Yahoo 5m data", "intraday_signal": "Unavailable"}
        return compute_session_indicators(hist)
    except Exception as exc:
        return pd.DataFrame(), {
            "tech_status": f"Offline / fetch error ({type(exc).__name__})",
            "intraday_signal": "Unavailable",
        }


def scan_watchlist_technicals(tickers: list[str], max_workers: int = 4) -> dict[str, dict[str, Any]]:
    """Concurrently fetch 5-min intraday indicators for a shortlist of tickers."""
    unique_tickers = list(dict.fromkeys(t for t in tickers if t))
    results: dict[str, dict[str, Any]] = {}
    if not unique_tickers:
        return results

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(unique_tickers)))) as pool:
        futs = {pool.submit(fetch_intraday_indicators, t): t for t in unique_tickers}
        for fut in as_completed(futs):
            ticker = futs[fut]
            try:
                _, summary = fut.result()
                results[ticker] = summary
            except Exception as exc:
                results[ticker] = {
                    "tech_status": f"Error ({type(exc).__name__})",
                    "intraday_signal": "Unavailable",
                }
    return results


def calculate_position_plan(
    capital: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
    rr_ratio: float = 2.0,
) -> dict[str, Any]:
    """Compute disciplined intraday position sizing, stop-loss risk, and target."""
    if capital <= 0 or risk_pct <= 0 or entry_price <= 0 or stop_loss <= 0 or entry_price == stop_loss:
        return {"valid": False}

    is_long = entry_price > stop_loss
    risk_per_share = abs(entry_price - stop_loss)
    max_risk_inr = capital * (risk_pct / 100.0)
    qty_by_risk = int(max_risk_inr // risk_per_share)
    max_qty_by_cap = int(capital // entry_price)
    qty = min(qty_by_risk, max_qty_by_cap)
    target = entry_price + (risk_per_share * rr_ratio) if is_long else entry_price - (risk_per_share * rr_ratio)
    position_value = qty * entry_price
    actual_risk = qty * risk_per_share
    expected_reward = qty * risk_per_share * rr_ratio

    return {
        "valid": True,
        "side": "LONG" if is_long else "SHORT",
        "qty": qty,
        "entry": round(entry_price, 2),
        "stop_loss": round(stop_loss, 2),
        "target": round(target, 2),
        "risk_per_share": round(risk_per_share, 2),
        "position_value": round(position_value, 2),
        "actual_risk": round(actual_risk, 2),
        "expected_reward": round(expected_reward, 2),
    }


def compute_5y_price_metrics(hist_df: pd.DataFrame, ticker_used: str = "") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute 50/200 DMA, multi-horizon returns, CAGR, and trend regime on daily OHLCV history."""
    if hist_df is None or hist_df.empty:
        return pd.DataFrame(), {"status": "No price history", "ticker": ticker_used}

    df = hist_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.rename(columns={c: str(c).strip().title() for c in df.columns})
    if "Close" not in df.columns:
        return pd.DataFrame(), {"status": "Incomplete price history", "ticker": ticker_used}

    df = df.dropna(subset=["Close"]).copy()
    if df.empty:
        return pd.DataFrame(), {"status": "No valid close prices", "ticker": ticker_used}

    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx
    df = df.sort_index()

    close = df["Close"].astype(float)
    df["dma50"] = close.rolling(50, min_periods=10).mean()
    df["dma200"] = close.rolling(200, min_periods=30).mean()

    latest_close = float(close.iloc[-1])
    first_close = float(close.iloc[0])
    start_dt = df.index[0]
    end_dt = df.index[-1]
    days_span = max(1, (end_dt - start_dt).days)
    years_span = days_span / 365.25

    total_ret_pct = ((latest_close - first_close) / first_close * 100.0) if first_close > 0 else 0.0
    if years_span >= 0.5 and first_close > 0 and latest_close > 0:
        cagr_pct: float | None = ((latest_close / first_close) ** (1.0 / years_span) - 1.0) * 100.0
    else:
        cagr_pct = None

    def _horizon_return(lookback_days: int) -> float | None:
        cutoff = end_dt - pd.Timedelta(days=lookback_days)
        sub = df[df.index >= cutoff]
        if len(sub) < 2 or float(sub["Close"].iloc[0]) <= 0:
            return None
        # Only report horizon return if series covers at least ~80% of the requested horizon
        actual_days = (end_dt - sub.index[0]).days
        if actual_days < lookback_days * 0.75:
            return None
        base = float(sub["Close"].iloc[0])
        return round((latest_close - base) / base * 100.0, 1)

    high_col = df["High"].astype(float) if "High" in df.columns else close
    low_col = df["Low"].astype(float) if "Low" in df.columns else close
    period_high = float(high_col.max())
    period_low = float(low_col.min())
    pct_from_high = ((latest_close - period_high) / period_high * 100.0) if period_high > 0 else 0.0

    dma50_val = float(df["dma50"].iloc[-1]) if pd.notna(df["dma50"].iloc[-1]) else None
    dma200_val = float(df["dma200"].iloc[-1]) if pd.notna(df["dma200"].iloc[-1]) else None

    if dma50_val is not None and dma200_val is not None:
        if latest_close > dma50_val and latest_close > dma200_val and dma50_val >= dma200_val:
            trend_label = "Strong uptrend (Above 50 & 200 DMA)"
        elif latest_close > dma200_val:
            trend_label = "Uptrend pullback (Above 200 DMA)"
        elif latest_close > dma50_val:
            trend_label = "Early recovery (Above 50 DMA)"
        else:
            trend_label = "Downtrend (Below 50 & 200 DMA)"
    elif dma50_val is not None:
        trend_label = "Above 50 DMA" if latest_close >= dma50_val else "Below 50 DMA"
    else:
        trend_label = "Short trading history"

    out = pd.DataFrame(
        {
            "date": df.index.strftime("%Y-%m-%d"),
            "Close": close.round(2).values,
            "DMA 50": df["dma50"].round(2).values,
            "DMA 200": df["dma200"].round(2).values,
            "Volume": df["Volume"].fillna(0).astype(float).values if "Volume" in df.columns else 0.0,
        }
    )

    summary = {
        "status": "OK",
        "ticker": ticker_used,
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "years_covered": round(years_span, 1),
        "latest_close": round(latest_close, 2),
        "period_high": round(period_high, 2),
        "period_low": round(period_low, 2),
        "pct_from_high": round(pct_from_high, 1),
        "return_total_pct": round(total_ret_pct, 1),
        "cagr_pct": round(cagr_pct, 1) if cagr_pct is not None else None,
        "return_1y_pct": _horizon_return(365),
        "return_3y_pct": _horizon_return(365 * 3),
        "dma50": round(dma50_val, 2) if dma50_val is not None else None,
        "dma200": round(dma200_val, 2) if dma200_val is not None else None,
        "trend_label": trend_label,
    }
    return out, summary


def fetch_5y_price_history(
    nse_symbol: str | None = None,
    bse_code: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch up to 5 years of daily price history from Yahoo Finance (.NS then .BO fallback)."""
    candidates: list[str] = []
    if nse_symbol and str(nse_symbol).strip():
        candidates.append(f"{str(nse_symbol).strip().upper()}.NS")
    if bse_code and str(bse_code).strip():
        candidates.append(f"{str(bse_code).strip()}.BO")

    if not candidates:
        return pd.DataFrame(), {"status": "No NSE/BSE ticker symbol available", "ticker": ""}

    last_err = "No Yahoo Finance data"
    try:
        import yfinance as yf

        for ticker in candidates:
            try:
                hist = yf.Ticker(ticker).history(period="5y", interval="1d", auto_adjust=True, timeout=6)
                if hist is not None and not hist.empty:
                    return compute_5y_price_metrics(hist, ticker_used=ticker)
            except Exception as exc:
                last_err = f"Fetch error ({type(exc).__name__})"
    except Exception as exc:
        last_err = f"Yahoo Finance unavailable ({type(exc).__name__})"

    return pd.DataFrame(), {"status": last_err, "ticker": candidates[0]}


def load_stock_institutional_activity(
    nse_symbol: str | None = None,
    bse_code: str | None = None,
    isin: str | None = None,
    fii_db_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load recent bulk/block deals and promoter pledges for a single company from nse_dashboard.db."""
    empty = {"deals": pd.DataFrame(), "pledges": pd.DataFrame()}
    resolved = fii_db_path or find_fii_dii_db_path()
    if not resolved or not resolved.exists():
        return empty

    sym = str(nse_symbol or "").strip().upper()
    bse = str(bse_code or "").strip().upper()
    isin_clean = str(isin or "").strip().upper()

    conn = sqlite3.connect(str(resolved), timeout=15.0)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        deal_frames: list[pd.DataFrame] = []
        if "large_deals" in tables and sym:
            df_n = pd.read_sql_query(
                "SELECT 'NSE' AS exchange, trade_date, deal_type, client_name, buy_sell, quantity, price, value_cr "
                "FROM large_deals WHERE UPPER(symbol) = ? ORDER BY trade_date DESC, value_cr DESC",
                conn,
                params=(sym,),
            )
            if not df_n.empty:
                deal_frames.append(df_n)
        if "bse_large_deals" in tables and (sym or bse):
            df_b = pd.read_sql_query(
                "SELECT 'BSE' AS exchange, trade_date, deal_type, client_name, buy_sell, quantity, price, value_cr "
                "FROM bse_large_deals WHERE UPPER(symbol) = ? OR UPPER(security_code) = ? "
                "ORDER BY trade_date DESC, value_cr DESC",
                conn,
                params=(sym, bse),
            )
            if not df_b.empty:
                deal_frames.append(df_b)

        pledge_frames: list[pd.DataFrame] = []
        if isin_clean:
            for exch, tbl in (("NSE", "nse_promoter_pledges"), ("BSE", "promoter_pledges")):
                if tbl in tables:
                    df_p = pd.read_sql_query(
                        f"SELECT '{exch}' AS exchange, trans_date, promoter_name, action_type, quantity, pct_equity, post_pledge_pct, lender "
                        f"FROM {tbl} WHERE UPPER(TRIM(isin)) = ? ORDER BY trans_date DESC, pct_equity DESC",
                        conn,
                        params=(isin_clean,),
                    )
                    if not df_p.empty:
                        pledge_frames.append(df_p)
    finally:
        conn.close()

    deals_df = pd.concat(deal_frames, ignore_index=True) if deal_frames else pd.DataFrame()
    if not deals_df.empty:
        deals_df["investor_group"] = deals_df["client_name"].map(classify_investor)
    pledges_df = pd.concat(pledge_frames, ignore_index=True) if pledge_frames else pd.DataFrame()
    return {"deals": deals_df, "pledges": pledges_df}
