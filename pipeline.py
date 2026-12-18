"""Multi-source extraction pipeline for NSE, BSE, Screener.in, and Yahoo Finance."""

from __future__ import annotations

import argparse
import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests

import db

NSE_EQUITY_CSV = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_NIFTY500_CSV = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
NSE_HOME = "https://www.nseindia.com"
NSE_SHP_PAGE = "https://www.nseindia.com/companies-listing/corporate-filings-shareholding-pattern"
NSE_BULK_SHP_API = "https://www.nseindia.com/api/corporate-share-holdings-master?index=equities"
NSE_BULK_PLEDGE_API = "https://www.nseindia.com/api/corporate-pledgedata?index=equities"

BSE_BASE = "https://api.bseindia.com/BseIndiaAPI/api"
BSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bseindia.com/",
    "Origin": "https://www.bseindia.com",
    "Accept": "application/json, text/plain, */*",
}


class RateLimiter:
    """Thread-safe minimum-interval rate limiter."""

    def __init__(self, min_interval_sec: float) -> None:
        self._min_interval = min_interval_sec
        self._lock = threading.Lock()
        self._next_time = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_time:
                time.sleep(self._next_time - now)
            self._next_time = time.monotonic() + self._min_interval


def parse_number(raw: Any) -> float | None:
    """Parse formatted Indian/financial numbers like '₹ 9,06,331 Cr.' or '+10.5%'."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        if pd.isna(raw):
            return None
        return float(raw)
    text = str(raw).strip()
    if not text or text in {"-", "--", "N/A", "NA", "None", "null", "nan"}:
        return None
    cleaned = re.sub(r"[₹$,%\s]|Cr\.?|Lac|Lakhs?", "", text, flags=re.IGNORECASE)
    cleaned = cleaned.replace(",", "")
    m = re.search(r"[-+]?\d*\.?\d+", cleaned)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _normalize_name(name: str | None) -> str:
    if not name:
        return ""
    return re.sub(r"\s+", " ", name.strip().upper())


def _short_name(name: str | None) -> str:
    norm = _normalize_name(name)
    for suffix in (" LIMITED", " LTD.", " LTD"):
        if norm.endswith(suffix):
            norm = norm[: -len(suffix)].strip()
    return norm


def _make_session() -> cffi_requests.Session:
    return cffi_requests.Session(impersonate="chrome")


def _fetch_nse_master_and_bulk() -> dict[str, Any]:
    """Download NSE EQUITY_L, NIFTY 500, bulk shareholding, and bulk promoter pledge."""
    session = _make_session()
    nse_df = pd.DataFrame()
    nifty500_isins: set[str] = set()
    nifty500_industries: dict[str, str] = {}
    shp_records: list[dict[str, Any]] = []
    pledge_records: list[dict[str, Any]] = []
    errors: list[str] = []

    try:
        r_eq = session.get(NSE_EQUITY_CSV, timeout=25)
        r_eq.raise_for_status()
        nse_df = pd.read_csv(io.BytesIO(r_eq.content))
        nse_df.columns = [c.strip() for c in nse_df.columns]
    except Exception as exc:
        errors.append(f"NSE EQUITY_L failed: {exc}")

    try:
        r_n5 = session.get(NSE_NIFTY500_CSV, timeout=25)
        r_n5.raise_for_status()
        n5_df = pd.read_csv(io.BytesIO(r_n5.content))
        n5_df.columns = [c.strip() for c in n5_df.columns]
        for _, row in n5_df.iterrows():
            isin = str(row.get("ISIN Code") or "").strip().upper()
            ind = str(row.get("Industry") or "").strip()
            if isin:
                nifty500_isins.add(isin)
                if ind:
                    nifty500_industries[isin] = ind
    except Exception as exc:
        errors.append(f"NSE NIFTY500 failed: {exc}")

    try:
        session.get(NSE_HOME, timeout=20)
        session.get(NSE_SHP_PAGE, timeout=20)
        hdrs = {"Referer": NSE_SHP_PAGE}

        r_shp = session.get(NSE_BULK_SHP_API, headers=hdrs, timeout=30)
        if r_shp.status_code == 200:
            raw_shp = r_shp.json()
            if isinstance(raw_shp, list):
                shp_records = raw_shp
        else:
            errors.append(f"NSE bulk shareholding HTTP {r_shp.status_code}")

        r_pl = session.get(NSE_BULK_PLEDGE_API, headers=hdrs, timeout=30)
        if r_pl.status_code == 200:
            raw_pl = r_pl.json()
            if isinstance(raw_pl, dict) and isinstance(raw_pl.get("data"), list):
                pledge_records = raw_pl["data"]
        else:
            errors.append(f"NSE bulk pledge HTTP {r_pl.status_code}")
    except Exception as exc:
        errors.append(f"NSE corporate bulk API failed: {exc}")

    return {
        "nse_df": nse_df,
        "nifty500_isins": nifty500_isins,
        "nifty500_industries": nifty500_industries,
        "shp_records": shp_records,
        "pledge_records": pledge_records,
        "errors": errors,
    }


def _fetch_bse_master() -> tuple[list[dict[str, Any]], str | None]:
    """Download BSE active equity scrip list."""
    try:
        resp = cffi_requests.get(
            f"{BSE_BASE}/ListofScripData/w",
            params={
                "Group": "",
                "Scripcode": "",
                "industry": "",
                "segment": "Equity",
                "status": "Active",
            },
            headers=BSE_HEADERS,
            impersonate="chrome",
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            return data, None
        return [], "Unexpected BSE ListofScripData payload"
    except Exception as exc:
        return [], f"BSE master list failed: {exc}"


def sync_universe_and_bulk_exchange_data(
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fetch full NSE + BSE company universe plus bulk NSE shareholding & pledge data."""
    db.init_db()
    started = db.utc_now_iso()

    def log(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    log("Downloading NSE equity master, NIFTY 500, and bulk shareholding/pledge...")
    nse_bundle = _fetch_nse_master_and_bulk()

    log("Downloading BSE active equity master list...")
    bse_rows, bse_err = _fetch_bse_master()

    errors = list(nse_bundle["errors"])
    if bse_err:
        errors.append(bse_err)

    merged: dict[str, dict[str, Any]] = {}
    nse_df: pd.DataFrame = nse_bundle["nse_df"]
    nifty500_isins: set[str] = nse_bundle["nifty500_isins"]
    nifty500_ind: dict[str, str] = nse_bundle["nifty500_industries"]

    if not nse_df.empty:
        for _, r in nse_df.iterrows():
            sym = str(r.get("SYMBOL") or "").strip().upper()
            name = str(r.get("NAME OF COMPANY") or "").strip()
            isin = str(r.get("ISIN NUMBER") or "").strip().upper()
            series = str(r.get("SERIES") or "").strip()
            fv = parse_number(r.get("FACE VALUE"))
            if not sym or not name:
                continue
            key = isin if len(isin) == 12 else f"NSE:{sym}"
            merged[key] = {
                "company_key": key,
                "isin": isin if len(isin) == 12 else None,
                "company_name": name,
                "nse_symbol": sym,
                "bse_code": None,
                "bse_id": None,
                "exchanges": "NSE",
                "series": series or None,
                "bse_group": None,
                "nifty500": 1 if isin in nifty500_isins else 0,
                "sector": None,
                "industry": nifty500_ind.get(isin),
                "face_value": fv,
                "market_cap_cr": None,
                "data_sources": "NSE",
                "sync_status": "pending",
            }

    for b in bse_rows:
        code = str(b.get("SCRIP_CD") or "").strip()
        bse_id = str(b.get("scrip_id") or "").strip()
        name = str(b.get("Issuer_Name") or b.get("Scrip_Name") or "").strip()
        isin = str(b.get("ISIN_NUMBER") or "").strip().upper()
        grp = str(b.get("GROUP") or "").strip() or None
        fv = parse_number(b.get("FACE_VALUE"))
        mcap = parse_number(b.get("Mktcap"))
        ind = str(b.get("INDUSTRY") or "").strip() or None
        if not code or not name:
            continue
        key = isin if len(isin) == 12 else f"BSE:{code}"
        if key in merged:
            entry = merged[key]
            entry["bse_code"] = code
            entry["bse_id"] = bse_id or None
            entry["exchanges"] = "NSE & BSE"
            entry["bse_group"] = grp
            entry["market_cap_cr"] = mcap if mcap is not None else entry["market_cap_cr"]
            entry["face_value"] = entry["face_value"] if entry["face_value"] is not None else fv
            entry["industry"] = entry["industry"] or ind
            entry["data_sources"] = "NSE, BSE"
        else:
            merged[key] = {
                "company_key": key,
                "isin": isin if len(isin) == 12 else None,
                "company_name": name,
                "nse_symbol": None,
                "bse_code": code,
                "bse_id": bse_id or None,
                "exchanges": "BSE",
                "series": None,
                "bse_group": grp,
                "nifty500": 1 if isin in nifty500_isins else 0,
                "sector": None,
                "industry": nifty500_ind.get(isin) or ind,
                "face_value": fv,
                "market_cap_cr": mcap,
                "data_sources": "BSE",
                "sync_status": "pending",
            }

    log(f"Upserting {len(merged):,} merged NSE & BSE companies into SQLite...")
    upserted = db.upsert_universe_rows(list(merged.values()))

    # Apply NSE bulk shareholding
    shp_updates: list[dict[str, Any]] = []
    seen_shp: set[str] = set()
    for rec in nse_bundle["shp_records"]:
        sym = str(rec.get("symbol") or "").strip().upper()
        isin = str(rec.get("isin") or "").strip().upper()
        prom = parse_number(rec.get("pr_and_prgrp"))
        uniq = isin or sym
        if not uniq or prom is None or uniq in seen_shp:
            continue
        seen_shp.add(uniq)
        shp_updates.append(
            {
                "isin": isin if len(isin) == 12 else None,
                "nse_symbol": sym or None,
                "promoter_holding_pct": round(prom, 2),
            }
        )
    if shp_updates:
        log(f"Applying NSE bulk shareholding across {len(shp_updates):,} companies...")
        db.apply_bulk_shareholding_updates(shp_updates)

    # Apply NSE bulk promoter pledging
    pledge_updates: list[dict[str, Any]] = []
    for rec in nse_bundle["pledge_records"]:
        cname = str(rec.get("comName") or "").strip()
        if not cname:
            continue
        tot_prom = parse_number(rec.get("totPromoterHolding"))
        prom_pledged_shares = parse_number(rec.get("totPromoterShares"))
        perc_prom_shp = parse_number(rec.get("percPromoterShares"))
        perc_tot_prom = parse_number(rec.get("percTotShares"))
        perc_prom_hold = parse_number(rec.get("percPromoterHolding"))

        if perc_prom_shp is None and tot_prom and tot_prom > 0 and prom_pledged_shares is not None:
            perc_prom_shp = round(min(100.0, (prom_pledged_shares / tot_prom) * 100.0), 2)

        pledge_pct = round(perc_prom_shp, 2) if perc_prom_shp is not None else None

        pledge_updates.append(
            {
                "norm_name": _normalize_name(cname),
                "short_name": _short_name(cname),
                "promoter_pledge_pct": pledge_pct,
                "promoter_pledge_total_pct": round(perc_tot_prom, 2) if perc_tot_prom is not None else None,
                "promoter_holding_pct": round(perc_prom_hold, 2) if perc_prom_hold is not None else None,
            }
        )
    if pledge_updates:
        log(f"Applying NSE bulk promoter pledge data ({len(pledge_updates):,} records)...")
        db.apply_bulk_pledge_updates(pledge_updates)

    db.record_sync_run(
        started_at=started,
        mode="universe_bulk",
        total_processed=upserted,
        succeeded=upserted if not errors else max(0, upserted - len(errors)),
        failed=len(errors),
        notes="; ".join(errors) if errors else "NSE & BSE master + bulk SHP/pledge synced",
    )
    return {
        "total_universe": upserted,
        "nse_rows": len(nse_df),
        "bse_rows": len(bse_rows),
        "bulk_shp_rows": len(shp_updates),
        "bulk_pledge_rows": len(pledge_updates),
        "errors": errors,
    }


def _fetch_bse_company(
    session: cffi_requests.Session, bse_code: str, limiter: RateLimiter
) -> dict[str, Any]:
    """Fetch BSE ComHeadernew, LTP, and Shareholding summary for one scrip code."""
    out: dict[str, Any] = {}
    used = False

    limiter.wait()
    try:
        r = session.get(
            f"{BSE_BASE}/ComHeadernew/w",
            params={"quotetype": "EQ", "scripcode": bse_code, "seriesid": ""},
            headers=BSE_HEADERS,
            timeout=15,
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, dict) and data.get("SecurityCode"):
                used = True
                out["eps"] = parse_number(data.get("EPS"))
                out["pe_ratio"] = parse_number(data.get("PE"))
                out["opm_pct"] = parse_number(data.get("OPM"))
                out["pb_ratio"] = parse_number(data.get("PB"))
                out["roe"] = parse_number(data.get("ROE"))
                if data.get("Sector"):
                    out["sector"] = str(data["Sector"]).strip()
                if data.get("IndustryNew") or data.get("Industry"):
                    out["industry"] = str(data.get("IndustryNew") or data.get("Industry")).strip()
    except Exception:
        pass

    limiter.wait()
    try:
        r_ltp = session.get(
            f"{BSE_BASE}/getScripHeaderData/w",
            params={"Debtflag": "", "scripcode": bse_code, "seriesid": ""},
            headers=BSE_HEADERS,
            timeout=15,
        )
        if r_ltp.status_code == 200:
            d_ltp = r_ltp.json()
            ltp = parse_number((d_ltp.get("CurrRate") or {}).get("LTP"))
            if ltp is not None:
                out["current_price"] = ltp
                used = True
    except Exception:
        pass

    limiter.wait()
    try:
        r_shp = session.get(
            f"{BSE_BASE}/shpSecSummery_New/w",
            params={"scripcode": bse_code, "qtrid": ""},
            headers=BSE_HEADERS,
            timeout=15,
        )
        if r_shp.status_code == 200:
            html_str = (r_shp.json() or {}).get("Data") or ""
            if html_str:
                soup = BeautifulSoup(html_str, "lxml")
                pledged_flag = None
                ndu_flag = None
                for tr in soup.select("tr"):
                    cells = [c.get_text(" ", strip=True) for c in tr.select("td, th")]
                    if len(cells) >= 2:
                        label = cells[0].lower()
                        if "promoters are pledge or otherwise encumbered" in label:
                            pledged_flag = cells[1].strip().lower()
                        elif "encumbered under non - disposal undertaking" in label:
                            ndu_flag = cells[1].strip().lower()
                        elif "(a) promoter & promoter group" in label:
                            for idx in (4, 3):
                                if idx < len(cells):
                                    val = parse_number(cells[idx])
                                    if val is not None and 0 <= val <= 100:
                                        out["promoter_holding_pct"] = val
                                        used = True
                                        break
                if pledged_flag == "no" and (ndu_flag in (None, "no")):
                    out["bse_no_pledge_confirmed"] = True
                    used = True
    except Exception:
        pass

    if used:
        out["_source"] = "BSE"
    return out


def _parse_screener_table(section: BeautifulSoup | None) -> tuple[list[str], dict[str, list[str]]]:
    """Extract header columns and row label -> cell list from a Screener section."""
    if not section:
        return [], {}
    table = section.select_one("table.data-table")
    if not table:
        return [], {}
    headers = [th.get_text(" ", strip=True) for th in table.select("thead th")]
    rows: dict[str, list[str]] = {}
    for tr in table.select("tbody tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.select("td")]
        if not cells:
            continue
        label = cells[0].replace("+", "").strip()
        rows[label] = cells[1:]
    return headers[1:] if len(headers) > 1 else headers, rows


def _latest_value(values: list[str], skip_ttm: bool = False, headers: list[str] | None = None) -> float | None:
    if not values:
        return None
    for idx in range(len(values) - 1, -1, -1):
        if skip_ttm and headers and idx < len(headers) and headers[idx].strip().upper() == "TTM":
            continue
        num = parse_number(values[idx])
        if num is not None:
            return num
    return None


def _compute_yoy_growth(values: list[str], headers: list[str]) -> float | None:
    """Compute YoY growth between last two annual periods (skipping TTM)."""
    annual_nums: list[float] = []
    for idx, raw in enumerate(values):
        hdr = headers[idx].strip().upper() if idx < len(headers) else ""
        if hdr == "TTM":
            continue
        num = parse_number(raw)
        if num is not None:
            annual_nums.append(num)
    if len(annual_nums) < 2:
        return None
    prev, curr = annual_nums[-2], annual_nums[-1]
    if prev == 0:
        return None
    if prev < 0 and curr > 0:
        return None
    return round(((curr - prev) / abs(prev)) * 100.0, 2)


def _fetch_screener_company(
    session: cffi_requests.Session,
    nse_symbol: str | None,
    bse_code: str | None,
    limiter: RateLimiter,
) -> tuple[dict[str, Any], list[tuple[str, str, str, int, float | None]]]:
    """Fetch Screener.in ratios, P&L, balance sheet, cash flows, and shareholding."""
    slugs: list[str] = []
    if nse_symbol:
        slugs.append(nse_symbol)
    if bse_code and bse_code not in slugs:
        slugs.append(bse_code)

    soup: BeautifulSoup | None = None
    for slug in slugs:
        for suffix in ("consolidated/", ""):
            url = f"https://www.screener.in/company/{slug}/{suffix}"
            for attempt in range(3):
                limiter.wait()
                try:
                    resp = session.get(url, timeout=20)
                except Exception:
                    break
                if resp.status_code == 429:
                    time.sleep(2.5 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    break
                cand = BeautifulSoup(resp.text, "lxml")
                pl_sec = cand.select_one("#profit-loss")
                pl_hdrs, pl_rows = _parse_screener_table(pl_sec)
                has_sales = any(
                    parse_number(v) is not None
                    for k, vals in pl_rows.items()
                    if "sales" in k.lower() or "revenue" in k.lower()
                    for v in vals
                )
                # Keep page if it has P&L data or is the standalone fallback
                if has_sales or suffix == "":
                    soup = cand
                    break
                break
            if soup is not None:
                break
        if soup is not None:
            break

    # Fallback via Screener search API if direct slug failed
    if soup is None and (bse_code or nse_symbol):
        q = bse_code or nse_symbol
        limiter.wait()
        try:
            rs = session.get(f"https://www.screener.in/api/company/search/?q={q}", timeout=15)
            if rs.status_code == 200:
                items = rs.json()
                if isinstance(items, list) and items and items[0].get("url"):
                    limiter.wait()
                    rp = session.get(f"https://www.screener.in{items[0]['url']}", timeout=20)
                    if rp.status_code == 200:
                        soup = BeautifulSoup(rp.text, "lxml")
        except Exception:
            pass

    if soup is None:
        return {}, []

    out: dict[str, Any] = {"_source": "Screener.in"}
    history: list[tuple[str, str, str, int, float | None]] = []

    # 1. Top ratios
    for li in soup.select("#top-ratios li"):
        name_el = li.select_one(".name")
        val_el = li.select_one(".value")
        if not name_el or not val_el:
            continue
        label = name_el.get_text(" ", strip=True).lower()
        val_text = val_el.get_text(" ", strip=True)
        if "market cap" in label:
            out["market_cap_cr"] = parse_number(val_text)
        elif "current price" in label:
            out["current_price"] = parse_number(val_text)
        elif "high / low" in label:
            parts = val_text.split("/")
            if len(parts) == 2:
                out["high_52w"] = parse_number(parts[0])
                out["low_52w"] = parse_number(parts[1])
        elif "stock p/e" in label:
            out["pe_ratio"] = parse_number(val_text)
        elif "book value" in label:
            out["book_value"] = parse_number(val_text)
        elif "dividend yield" in label:
            out["dividend_yield_pct"] = parse_number(val_text)
        elif "roce" in label:
            out["roce"] = parse_number(val_text)
        elif "roe" in label:
            out["roe"] = parse_number(val_text)
        elif "face value" in label:
            out["face_value"] = parse_number(val_text)

    if out.get("current_price") and out.get("book_value") and out["book_value"] > 0:
        out["pb_ratio"] = round(out["current_price"] / out["book_value"], 2)

    # Sector & Industry breadcrumbs in #peers
    peers_sec = soup.select_one("#peers")
    if peers_sec:
        links = [a.get_text(" ", strip=True) for a in peers_sec.select("p.sub a")]
        if len(links) >= 1 and links[0]:
            out["sector"] = links[0]
        if len(links) >= 2 and links[1]:
            out["industry"] = links[1]

    # 2. Profit & Loss + Ranges tables
    pl_sec = soup.select_one("#profit-loss")
    pl_hdrs, pl_rows = _parse_screener_table(pl_sec)
    sales_key = next((k for k in pl_rows if k.lower().startswith("sales") or k.lower().startswith("revenue")), None)
    sales_growth_key = next((k for k in pl_rows if "sales growth" in k.lower() or "revenue growth" in k.lower()), None)
    opm_key = next((k for k in pl_rows if "opm" in k.lower() or "financing margin" in k.lower()), None)
    np_key = next((k for k in pl_rows if k.lower().startswith("net profit")), None)
    eps_key = next((k for k in pl_rows if "eps in rs" in k.lower()), None)
    op_prof_key = next((k for k in pl_rows if k.lower().startswith("operating profit") or k.lower().startswith("financing profit")), None)

    if sales_growth_key:
        out["revenue_growth_yoy"] = _latest_value(pl_rows[sales_growth_key])
    if opm_key:
        out["opm_pct"] = _latest_value(pl_rows[opm_key])
    if eps_key:
        out["eps"] = _latest_value(pl_rows[eps_key])

    if pl_sec:
        for box in pl_sec.select("table.ranges-table"):
            title_th = box.select_one("th")
            title = title_th.get_text(" ", strip=True).lower() if title_th else ""
            kv: dict[str, float | None] = {}
            for tr in box.select("tr"):
                tds = [td.get_text(" ", strip=True) for td in tr.select("td")]
                if len(tds) == 2:
                    kv[tds[0].lower()] = parse_number(tds[1])
            if "sales growth" in title:
                if kv.get("ttm:") is not None:
                    out["revenue_growth_yoy"] = kv["ttm:"]
                elif out.get("revenue_growth_yoy") is None and kv.get("last year:") is not None:
                    out["revenue_growth_yoy"] = kv["last year:"]
                if kv.get("3 years:") is not None:
                    out["revenue_growth_3y"] = kv["3 years:"]
            elif "profit growth" in title:
                if kv.get("ttm:") is not None:
                    out["net_profit_growth_yoy"] = kv["ttm:"]
                elif kv.get("last year:") is not None:
                    out["net_profit_growth_yoy"] = kv["last year:"]
                if kv.get("3 years:") is not None:
                    out["net_profit_growth_3y"] = kv["3 years:"]

    if out.get("revenue_growth_yoy") is None and sales_key:
        out["revenue_growth_yoy"] = _compute_yoy_growth(pl_rows[sales_key], pl_hdrs)
    if out.get("net_profit_growth_yoy") is None and np_key:
        out["net_profit_growth_yoy"] = _compute_yoy_growth(pl_rows[np_key], pl_hdrs)

    for metric_name, key_name in [
        ("Sales", sales_key),
        ("Operating Profit", op_prof_key),
        ("OPM %", opm_key),
        ("Net Profit", np_key),
        ("EPS", eps_key),
    ]:
        if key_name:
            for idx, (per, raw_val) in enumerate(zip(pl_hdrs, pl_rows[key_name])):
                if per:
                    history.append(("profit_loss", metric_name, per, idx, parse_number(raw_val)))

    # 3. Balance Sheet -> Debt to Equity
    bs_hdrs, bs_rows = _parse_screener_table(soup.select_one("#balance-sheet"))
    eq_cap = _latest_value(bs_rows.get("Equity Capital", []))
    reserves = _latest_value(bs_rows.get("Reserves", []))
    borrow_key = "Borrowings" if "Borrowings" in bs_rows else ("Borrowing" if "Borrowing" in bs_rows else None)
    borrowings = _latest_value(bs_rows.get(borrow_key, [])) if borrow_key else None
    if borrowings is not None and eq_cap is not None:
        total_equity = eq_cap + (reserves or 0.0)
        if total_equity > 0:
            out["debt_to_equity"] = round(borrowings / total_equity, 2)

    if bs_hdrs and borrow_key:
        for idx, (per, raw_val) in enumerate(zip(bs_hdrs, bs_rows[borrow_key])):
            if per:
                history.append(("balance_sheet", "Borrowings", per, idx, parse_number(raw_val)))

    # 4. Cash Flow -> Free Cash Flow
    cf_hdrs, cf_rows = _parse_screener_table(soup.select_one("#cash-flow"))
    fcf_key = next((k for k in cf_rows if "free cash flow" in k.lower()), None)
    cfo_key = next((k for k in cf_rows if "operating activity" in k.lower()), None)
    if fcf_key:
        out["free_cash_flow_cr"] = _latest_value(cf_rows[fcf_key])
        for idx, (per, raw_val) in enumerate(zip(cf_hdrs, cf_rows[fcf_key])):
            if per:
                history.append(("cash_flow", "Free Cash Flow", per, idx, parse_number(raw_val)))
    if cfo_key:
        for idx, (per, raw_val) in enumerate(zip(cf_hdrs, cf_rows[cfo_key])):
            if per:
                history.append(("cash_flow", "Operating Cash Flow", per, idx, parse_number(raw_val)))

    # 5. Ratios -> ROCE %
    rat_hdrs, rat_rows = _parse_screener_table(soup.select_one("#ratios"))
    roce_key = next((k for k in rat_rows if "roce" in k.lower()), None)
    if roce_key:
        if out.get("roce") is None:
            out["roce"] = _latest_value(rat_rows[roce_key])
        for idx, (per, raw_val) in enumerate(zip(rat_hdrs, rat_rows[roce_key])):
            if per:
                history.append(("ratios", "ROCE %", per, idx, parse_number(raw_val)))

    # 6. Shareholding (quarterly table inside #shareholding)
    sh_sec = soup.select_one("#shareholding")
    if sh_sec:
        q_table = sh_sec.select_one("#quarterly-shp table.data-table") or sh_sec.select_one("table.data-table")
        if q_table:
            sh_hdrs = [th.get_text(" ", strip=True) for th in q_table.select("thead th")][1:]
            sh_rows: dict[str, list[str]] = {}
            for tr in q_table.select("tbody tr"):
                cells = [td.get_text(" ", strip=True) for td in tr.select("td")]
                if cells:
                    sh_rows[cells[0].replace("+", "").strip()] = cells[1:]
            for idx_k, target_name in [
                ("Promoters", "Promoters %"),
                ("FIIs", "FIIs %"),
                ("DIIs", "DIIs %"),
                ("Public", "Public %"),
            ]:
                if idx_k in sh_rows:
                    if idx_k == "Promoters":
                        prom_latest = _latest_value(sh_rows[idx_k])
                        if prom_latest is not None:
                            out["promoter_holding_pct"] = prom_latest
                    for idx, (per, raw_val) in enumerate(zip(sh_hdrs, sh_rows[idx_k])):
                        if per:
                            history.append(("shareholding", target_name, per, idx, parse_number(raw_val)))

    return out, history


def _fetch_yfinance_fallback(nse_symbol: str | None, bse_code: str | None) -> dict[str, Any]:
    """Fallback fundamental fetch from Yahoo Finance for missing fields."""
    candidates: list[str] = []
    if nse_symbol:
        candidates.append(f"{nse_symbol}.NS")
    if bse_code:
        candidates.append(f"{bse_code}.BO")

    for ticker_str in candidates:
        try:
            info = yf.Ticker(ticker_str).info
            if not isinstance(info, dict) or not info:
                continue
            out: dict[str, Any] = {"_source": "Yahoo Finance"}
            if info.get("trailingEps") is not None:
                out["eps"] = round(float(info["trailingEps"]), 2)
            if info.get("trailingPE") is not None:
                out["pe_ratio"] = round(float(info["trailingPE"]), 2)
            if info.get("priceToBook") is not None:
                out["pb_ratio"] = round(float(info["priceToBook"]), 2)
            if info.get("returnOnEquity") is not None:
                out["roe"] = round(float(info["returnOnEquity"]) * 100.0, 2)
            if info.get("debtToEquity") is not None:
                out["debt_to_equity"] = round(float(info["debtToEquity"]) / 100.0, 2)
            if info.get("operatingMargins") is not None:
                out["opm_pct"] = round(float(info["operatingMargins"]) * 100.0, 2)
            if info.get("revenueGrowth") is not None:
                out["revenue_growth_yoy"] = round(float(info["revenueGrowth"]) * 100.0, 2)
            if info.get("earningsGrowth") is not None:
                out["net_profit_growth_yoy"] = round(float(info["earningsGrowth"]) * 100.0, 2)
            if info.get("freeCashflow") is not None:
                out["free_cash_flow_cr"] = round(float(info["freeCashflow"]) / 1e7, 2)
            if info.get("heldPercentInsiders") is not None:
                out["promoter_holding_pct"] = round(float(info["heldPercentInsiders"]) * 100.0, 2)
            if info.get("marketCap") is not None:
                out["market_cap_cr"] = round(float(info["marketCap"]) / 1e7, 2)
            if info.get("currentPrice") is not None:
                out["current_price"] = round(float(info["currentPrice"]), 2)
            if info.get("sector"):
                out["sector"] = str(info["sector"]).strip()
            if info.get("industry"):
                out["industry"] = str(info["industry"]).strip()
            return out
        except Exception:
            continue
    return {}


def enrich_single_company(
    company: dict[str, Any],
    screener_limiter: RateLimiter,
    bse_limiter: RateLimiter,
) -> tuple[bool, str]:
    """Fetch and merge Screener, BSE, NSE-bulk, and yfinance fallback data for one company."""
    key = company["company_key"]
    nse_sym = company.get("nse_symbol")
    bse_code = company.get("bse_code")

    session = _make_session()
    sources: list[str] = []
    if nse_sym:
        sources.append("NSE")

    bse_data: dict[str, Any] = {}
    if bse_code:
        bse_data = _fetch_bse_company(session, bse_code, bse_limiter)
        if bse_data.get("_source"):
            sources.append("BSE")

    scr_data, history = _fetch_screener_company(session, nse_sym, bse_code, screener_limiter)
    if scr_data.get("_source"):
        sources.append("Screener.in")

    # Merge fields: Screener primary for fundamentals/growth/ROCE/FCF/D-E, BSE for live PE/PB/LTP/sector,
    # existing NSE bulk values preserved for promoter_pledge_pct (with BSE confirmed-no-pledge fallback).
    merged: dict[str, Any] = {}
    fundamental_keys = [
        "market_cap_cr",
        "current_price",
        "high_52w",
        "low_52w",
        "face_value",
        "eps",
        "revenue_growth_yoy",
        "revenue_growth_3y",
        "net_profit_growth_yoy",
        "net_profit_growth_3y",
        "roe",
        "roce",
        "debt_to_equity",
        "opm_pct",
        "pe_ratio",
        "pb_ratio",
        "free_cash_flow_cr",
        "dividend_yield_pct",
        "book_value",
        "sector",
        "industry",
    ]
    for fld in fundamental_keys:
        val = scr_data.get(fld)
        if val is None:
            val = bse_data.get(fld)
        if val is None:
            val = company.get(fld)
        if val is not None:
            merged[fld] = val

    # Promoter holding: prefer Screener latest quarterly / NSE bulk / BSE
    prom_hold = (
        scr_data.get("promoter_holding_pct")
        if scr_data.get("promoter_holding_pct") is not None
        else company.get("promoter_holding_pct")
    )
    if prom_hold is None:
        prom_hold = bse_data.get("promoter_holding_pct")
    if prom_hold is not None:
        merged["promoter_holding_pct"] = round(float(prom_hold), 2)

    # Promoter pledging: prefer NSE bulk SAST/SHP pledge; if missing and BSE SHP confirms No -> 0.0
    if company.get("promoter_pledge_pct") is not None:
        merged["promoter_pledge_pct"] = company["promoter_pledge_pct"]
    elif bse_data.get("bse_no_pledge_confirmed"):
        merged["promoter_pledge_pct"] = 0.0
        merged["promoter_pledge_total_pct"] = 0.0

    # Yahoo Finance fallback if key metrics remain missing
    needed = ("eps", "pe_ratio", "pb_ratio", "roe", "debt_to_equity", "opm_pct", "free_cash_flow_cr")
    if sum(1 for k in needed if merged.get(k) is None) >= 3:
        yf_data = _fetch_yfinance_fallback(nse_sym, bse_code)
        if yf_data.get("_source"):
            sources.append("Yahoo Finance")
            for k, v in yf_data.items():
                if k != "_source" and merged.get(k) is None and v is not None:
                    merged[k] = v

    # Deduplicate sources nicely
    uniq_sources = list(dict.fromkeys(sources))
    merged["data_sources"] = ", ".join(uniq_sources) if uniq_sources else company.get("data_sources")
    merged["last_synced_at"] = db.utc_now_iso()

    has_core = any(merged.get(k) is not None for k in ("eps", "pe_ratio", "roe", "roce", "opm_pct"))
    if has_core:
        merged["sync_status"] = "synced"
        merged["sync_error"] = None
        db.update_company_fundamentals(key, merged, history_rows=history or None)
        return True, f"Synced {company.get('nse_symbol') or company.get('bse_code') or key}"

    merged["sync_status"] = "error"
    merged["sync_error"] = "No fundamental data returned from BSE, Screener.in, or Yahoo Finance"
    db.update_company_fundamentals(key, merged)
    return False, f"No fundamentals for {company.get('company_name')}"


def enrich_batch(
    scope: str = "top_mcap",
    limit: int = 100,
    include_synced: bool = False,
    symbols: list[str] | None = None,
    max_workers: int = 2,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run resumable multi-source enrichment across selected companies."""
    db.init_db()
    started = db.utc_now_iso()
    targets = db.select_companies_to_enrich(
        scope=scope, limit=limit, include_synced=include_synced, symbols=symbols
    )
    total = len(targets)
    if total == 0:
        return {"total": 0, "succeeded": 0, "failed": 0}

    screener_limiter = RateLimiter(0.45)
    bse_limiter = RateLimiter(0.25)

    succeeded = 0
    failed = 0
    done = 0

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = {
            pool.submit(enrich_single_company, comp, screener_limiter, bse_limiter): comp
            for comp in targets
        }
        for fut in as_completed(futures):
            done += 1
            comp = futures[fut]
            try:
                ok, msg = fut.result()
                if ok:
                    succeeded += 1
                else:
                    failed += 1
            except Exception as exc:
                failed += 1
                msg = f"Error on {comp.get('company_name')}: {exc}"
                db.update_company_fundamentals(
                    comp["company_key"],
                    {
                        "sync_status": "error",
                        "sync_error": str(exc)[:300],
                        "last_synced_at": db.utc_now_iso(),
                    },
                )
            if progress_cb:
                progress_cb(done, total, msg)

    db.record_sync_run(
        started_at=started,
        mode=f"enrich_{scope}",
        total_processed=total,
        succeeded=succeeded,
        failed=failed,
        notes=f"scope={scope}, limit={limit}",
    )
    return {"total": total, "succeeded": succeeded, "failed": failed}


def main() -> None:
    parser = argparse.ArgumentParser(description="NSE & BSE fundamental data extraction pipeline")
    parser.add_argument("--sync-universe", action="store_true", help="Sync NSE/BSE master + bulk SHP/pledge")
    parser.add_argument(
        "--scope",
        choices=["top_mcap", "nifty500", "pending_all"],
        default="top_mcap",
        help="Which queue of companies to enrich",
    )
    parser.add_argument("--limit", type=int, default=100, help="Max companies to enrich in this batch")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent worker threads (keep 1-3)")
    parser.add_argument("--symbols", nargs="+", help="Specific NSE symbols or BSE codes to refresh")
    parser.add_argument("--include-synced", action="store_true", help="Re-sync already synced companies")
    args = parser.parse_args()

    if args.sync_universe or db.get_sync_stats()["total"] == 0:
        res = sync_universe_and_bulk_exchange_data(progress_cb=lambda m: print(f"[UNIVERSE] {m}"))
        print("Universe sync summary:", res)

    if args.symbols or args.limit > 0:
        res = enrich_batch(
            scope=args.scope,
            limit=args.limit,
            include_synced=args.include_synced or bool(args.symbols),
            symbols=args.symbols,
            max_workers=args.workers,
            progress_cb=lambda d, t, m: print(f"[{d}/{t}] {m}", flush=True) if (d % 10 == 0 or d == t) else None,
        )
        print("Enrichment summary:", res)


if __name__ == "__main__":
    main()
