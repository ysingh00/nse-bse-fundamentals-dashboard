# NSE & BSE Listed Companies Fundamentals Dashboard

Multi-source extraction pipeline and interactive BI dashboard covering **all ~5,300+ NSE & BSE listed companies** across all 12 core fundamental metrics:

1. **EPS (₹)**
2. **Revenue growth (%)** (YoY / TTM + 3Y CAGR)
3. **Net profit growth (%)** (YoY / TTM + 3Y CAGR)
4. **ROE (%)**
5. **ROCE (%)**
6. **Debt to equity (x)**
7. **Operating profit margin (%)** (including Financing Margin % for banks/NBFCs)
8. **P/E ratio**
9. **P/B ratio**
10. **Free cash flow (₹ Cr)**
11. **Promoter holding (%)**
12. **Promoter pledging (%)**

## Data Sources

- **NSE India** (`EQUITY_L.csv`, `ind_nifty500list.csv`, `corporate-share-holdings-master`, `corporate-pledgedata`)
- **BSE India** (`ListofScripData`, `ComHeadernew`, `getScripHeaderData`, `shpSecSummery_New`)
- **Screener.in** (Consolidated & Standalone ratios, P&L, Balance Sheet, Cash Flows, Shareholding, historical series)
- **Yahoo Finance (`yfinance`)** (`.NS` / `.BO` fallback for missing ratios)

## Quick Start

```powershell
# 1. Sync full NSE + BSE universe (~5,300+ companies) and enrich a batch
.venv\Scripts\python.exe pipeline.py --sync-universe --limit 100 --workers 2

# 2. Launch the interactive dashboard
.venv\Scripts\streamlit.exe run app.py
```

## Full Universe Sync (Resumable)

To enrich every remaining NSE & BSE listed company incrementally with checkpointing in SQLite (`data/fundamentals.db`):

```powershell
.venv\Scripts\python.exe pipeline.py --scope pending_all --limit 5500 --workers 2
```
