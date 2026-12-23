"""SQLite-backed paper trading wallet and technical buy/sell indicator engine."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WALLET_DB_PATH = Path(os.environ.get("PAPER_WALLET_DB_PATH", str(DATA_DIR / "paper_wallet.db")))
DEFAULT_STARTING_CASH = 1_000_000.0  # ₹10,00,000 virtual capital


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _local_now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def wallet_conn(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a WAL-mode SQLite connection for the paper wallet."""
    target = db_path or WALLET_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_wallet_db(db_path: Path | None = None) -> None:
    """Create paper wallet tables and seed starting cash if empty."""
    with wallet_conn(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS wallet_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                starting_cash REAL NOT NULL,
                cash_balance REAL NOT NULL,
                realized_pnl REAL NOT NULL DEFAULT 0.0,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS positions (
                symbol TEXT PRIMARY KEY,
                company_name TEXT NOT NULL,
                yf_ticker TEXT NOT NULL,
                qty INTEGER NOT NULL,
                avg_price REAL NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                symbol TEXT NOT NULL,
                company_name TEXT NOT NULL,
                yf_ticker TEXT NOT NULL,
                side TEXT NOT NULL,
                order_type TEXT NOT NULL,
                qty INTEGER NOT NULL,
                limit_price REAL,
                executed_price REAL,
                total_value REAL NOT NULL,
                realized_pnl REAL,
                status TEXT NOT NULL,
                notes TEXT
            )
            """
        )
        row = conn.execute("SELECT id FROM wallet_state WHERE id = 1").fetchone()
        if not row:
            conn.execute(
                """
                INSERT INTO wallet_state (id, starting_cash, cash_balance, realized_pnl, updated_at)
                VALUES (1, ?, ?, 0.0, ?)
                """,
                (DEFAULT_STARTING_CASH, DEFAULT_STARTING_CASH, _local_now()),
            )


def get_wallet_state(db_path: Path | None = None) -> dict[str, Any]:
    """Return current wallet cash, starting capital, and realized P&L."""
    init_wallet_db(db_path)
    with wallet_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM wallet_state WHERE id = 1").fetchone()
        return dict(row) if row else {
            "starting_cash": DEFAULT_STARTING_CASH,
            "cash_balance": DEFAULT_STARTING_CASH,
            "realized_pnl": 0.0,
            "updated_at": _local_now(),
        }


def reset_wallet(starting_cash: float = DEFAULT_STARTING_CASH, db_path: Path | None = None) -> None:
    """Clear all positions and orders and reset virtual cash balance."""
    init_wallet_db(db_path)
    amount = max(1_000.0, float(starting_cash))
    with wallet_conn(db_path) as conn:
        conn.execute("DELETE FROM positions")
        conn.execute("DELETE FROM orders")
        conn.execute(
            """
            UPDATE wallet_state
            SET starting_cash = ?, cash_balance = ?, realized_pnl = 0.0, updated_at = ?
            WHERE id = 1
            """,
            (amount, amount, _local_now()),
        )


def get_positions_df(db_path: Path | None = None) -> pd.DataFrame:
    """Load all open holdings."""
    init_wallet_db(db_path)
    with wallet_conn(db_path) as conn:
        return pd.read_sql_query(
            "SELECT symbol, company_name, yf_ticker, qty, avg_price, updated_at FROM positions WHERE qty > 0 ORDER BY symbol ASC",
            conn,
        )


def get_orders_df(status: str | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """Load orders optionally filtered by status ('PENDING', 'EXECUTED', 'CANCELLED')."""
    init_wallet_db(db_path)
    with wallet_conn(db_path) as conn:
        if status:
            return pd.read_sql_query(
                "SELECT * FROM orders WHERE status = ? ORDER BY id DESC",
                conn,
                params=(status,),
            )
        return pd.read_sql_query("SELECT * FROM orders ORDER BY id DESC", conn)


def _execute_fill(
    conn: sqlite3.Connection,
    *,
    symbol: str,
    company_name: str,
    yf_ticker: str,
    side: str,
    qty: int,
    fill_price: float,
) -> tuple[bool, str, float | None]:
    """Apply a filled BUY or SELL trade atomically inside an open transaction."""
    state = conn.execute("SELECT * FROM wallet_state WHERE id = 1").fetchone()
    cash = float(state["cash_balance"])
    realized_total = float(state["realized_pnl"])
    trade_val = round(qty * fill_price, 2)
    now_str = _local_now()

    pos = conn.execute("SELECT * FROM positions WHERE symbol = ?", (symbol,)).fetchone()
    if side == "BUY":
        if trade_val > cash + 0.01:
            return False, f"Insufficient cash (need ₹{trade_val:,.2f}, available ₹{cash:,.2f}).", None
        new_cash = round(cash - trade_val, 2)
        if pos:
            old_qty = int(pos["qty"])
            old_avg = float(pos["avg_price"])
            new_qty = old_qty + qty
            new_avg = round(((old_qty * old_avg) + trade_val) / new_qty, 4)
            conn.execute(
                "UPDATE positions SET qty = ?, avg_price = ?, updated_at = ? WHERE symbol = ?",
                (new_qty, new_avg, now_str, symbol),
            )
        else:
            conn.execute(
                """
                INSERT INTO positions (symbol, company_name, yf_ticker, qty, avg_price, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (symbol, company_name, yf_ticker, qty, round(fill_price, 4), now_str),
            )
        conn.execute(
            "UPDATE wallet_state SET cash_balance = ?, updated_at = ? WHERE id = 1",
            (new_cash, now_str),
        )
        return True, f"Bought {qty:,} {symbol} @ ₹{fill_price:,.2f} (₹{trade_val:,.2f}).", None

    # SELL
    if not pos or int(pos["qty"]) < qty:
        held = int(pos["qty"]) if pos else 0
        return False, f"Not enough shares to sell (requested {qty:,}, holding {held:,}).", None
    old_qty = int(pos["qty"])
    avg_price = float(pos["avg_price"])
    trade_pnl = round((fill_price - avg_price) * qty, 2)
    new_qty = old_qty - qty
    new_cash = round(cash + trade_val, 2)
    new_realized = round(realized_total + trade_pnl, 2)

    if new_qty == 0:
        conn.execute("DELETE FROM positions WHERE symbol = ?", (symbol,))
    else:
        conn.execute(
            "UPDATE positions SET qty = ?, updated_at = ? WHERE symbol = ?",
            (new_qty, now_str, symbol),
        )
    conn.execute(
        "UPDATE wallet_state SET cash_balance = ?, realized_pnl = ?, updated_at = ? WHERE id = 1",
        (new_cash, new_realized, now_str),
    )
    pnl_sign = "+" if trade_pnl >= 0 else ""
    return (
        True,
        f"Sold {qty:,} {symbol} @ ₹{fill_price:,.2f} (P&L: {pnl_sign}₹{trade_pnl:,.2f}).",
        trade_pnl,
    )


def place_order(
    *,
    symbol: str,
    company_name: str,
    yf_ticker: str,
    side: str,
    order_type: str,
    qty: int,
    live_price: float,
    limit_price: float | None = None,
    db_path: Path | None = None,
) -> tuple[bool, str]:
    """Place a MARKET (instant fill) or LIMIT (pending until price hit) paper order."""
    init_wallet_db(db_path)
    side_u = side.upper().strip()
    otype_u = order_type.upper().strip()
    sym = symbol.upper().strip()

    if side_u not in {"BUY", "SELL"}:
        return False, "Invalid order side."
    if otype_u not in {"MARKET", "LIMIT"}:
        return False, "Invalid order type."
    if qty <= 0:
        return False, "Quantity must be at least 1."
    if live_price <= 0:
        return False, "Live price unavailable for this stock."

    now_str = _local_now()
    with wallet_conn(db_path) as conn:
        if otype_u == "LIMIT":
            if limit_price is None or limit_price <= 0:
                return False, "Please enter a valid positive limit price."
            # Auto-fill immediately if market already satisfies the limit price.
            triggered = (side_u == "BUY" and live_price <= limit_price) or (
                side_u == "SELL" and live_price >= limit_price
            )
            if triggered:
                fill_p = float(live_price)
                ok, msg, trade_pnl = _execute_fill(
                    conn,
                    symbol=sym,
                    company_name=company_name,
                    yf_ticker=yf_ticker,
                    side=side_u,
                    qty=int(qty),
                    fill_price=fill_p,
                )
                if not ok:
                    return False, msg
                conn.execute(
                    """
                    INSERT INTO orders (
                        created_at, updated_at, symbol, company_name, yf_ticker,
                        side, order_type, qty, limit_price, executed_price,
                        total_value, realized_pnl, status, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'EXECUTED', ?)
                    """,
                    (
                        now_str,
                        now_str,
                        sym,
                        company_name,
                        yf_ticker,
                        side_u,
                        "LIMIT",
                        int(qty),
                        round(float(limit_price), 2),
                        round(fill_p, 2),
                        round(fill_p * int(qty), 2),
                        trade_pnl,
                        f"Limit ₹{limit_price:,.2f} filled immediately at ₹{fill_p:,.2f}",
                    ),
                )
                return True, f"Limit triggered immediately! {msg}"

            # Otherwise park in live pending orders book
            est_val = round(float(limit_price) * int(qty), 2)
            if side_u == "BUY":
                cash = float(conn.execute("SELECT cash_balance FROM wallet_state WHERE id = 1").fetchone()["cash_balance"])
                if est_val > cash + 0.01:
                    return False, f"Insufficient cash for limit order (need ₹{est_val:,.2f}, available ₹{cash:,.2f})."
            else:
                pos = conn.execute("SELECT qty FROM positions WHERE symbol = ?", (sym,)).fetchone()
                held = int(pos["qty"]) if pos else 0
                if qty > held:
                    return False, f"Insufficient shares for sell limit (requested {qty:,}, holding {held:,})."

            conn.execute(
                """
                INSERT INTO orders (
                    created_at, updated_at, symbol, company_name, yf_ticker,
                    side, order_type, qty, limit_price, executed_price,
                    total_value, realized_pnl, status, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, 'PENDING', ?)
                """,
                (
                    now_str,
                    now_str,
                    sym,
                    company_name,
                    yf_ticker,
                    side_u,
                    "LIMIT",
                    int(qty),
                    round(float(limit_price), 2),
                    est_val,
                    f"Waiting for live price {'<=' if side_u == 'BUY' else '>='} ₹{limit_price:,.2f}",
                ),
            )
            return True, f"Pending {side_u} limit order placed for {qty:,} {sym} @ ₹{limit_price:,.2f}."

        # MARKET order
        fill_p = float(live_price)
        ok, msg, trade_pnl = _execute_fill(
            conn,
            symbol=sym,
            company_name=company_name,
            yf_ticker=yf_ticker,
            side=side_u,
            qty=int(qty),
            fill_price=fill_p,
        )
        if not ok:
            return False, msg
        conn.execute(
            """
            INSERT INTO orders (
                created_at, updated_at, symbol, company_name, yf_ticker,
                side, order_type, qty, limit_price, executed_price,
                total_value, realized_pnl, status, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, 'EXECUTED', ?)
            """,
            (
                now_str,
                now_str,
                sym,
                company_name,
                yf_ticker,
                side_u,
                "MARKET",
                int(qty),
                round(fill_p, 2),
                round(fill_p * int(qty), 2),
                trade_pnl,
                "Market order executed at live price",
            ),
        )
        return True, msg


def cancel_order(order_id: int, db_path: Path | None = None) -> tuple[bool, str]:
    """Cancel a pending limit order."""
    init_wallet_db(db_path)
    with wallet_conn(db_path) as conn:
        row = conn.execute("SELECT status, symbol FROM orders WHERE id = ?", (order_id,)).fetchone()
        if not row:
            return False, f"Order #{order_id} not found."
        if row["status"] != "PENDING":
            return False, f"Order #{order_id} is already {row['status']}."
        conn.execute(
            "UPDATE orders SET status = 'CANCELLED', updated_at = ?, notes = 'Cancelled by user' WHERE id = ?",
            (_local_now(), order_id),
        )
        return True, f"Cancelled pending order #{order_id} ({row['symbol']})."


def execute_pending_order_now(
    order_id: int, live_price: float, db_path: Path | None = None
) -> tuple[bool, str]:
    """Manually execute a pending limit order at the current live price."""
    init_wallet_db(db_path)
    if live_price <= 0:
        return False, "Live price unavailable."
    with wallet_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        if not row or row["status"] != "PENDING":
            return False, "Order is not pending."
        ok, msg, trade_pnl = _execute_fill(
            conn,
            symbol=str(row["symbol"]),
            company_name=str(row["company_name"]),
            yf_ticker=str(row["yf_ticker"]),
            side=str(row["side"]),
            qty=int(row["qty"]),
            fill_price=float(live_price),
        )
        if not ok:
            return False, msg
        conn.execute(
            """
            UPDATE orders
            SET status = 'EXECUTED', executed_price = ?, total_value = ?, realized_pnl = ?,
                updated_at = ?, notes = ?
            WHERE id = ?
            """,
            (
                round(float(live_price), 2),
                round(float(live_price) * int(row["qty"]), 2),
                trade_pnl,
                _local_now(),
                f"Executed manually at live price ₹{live_price:,.2f}",
                order_id,
            ),
        )
        return True, msg


def check_and_fill_limit_orders(
    quotes: dict[str, dict[str, float]], db_path: Path | None = None
) -> list[str]:
    """Check all pending limit orders against live quotes and execute any that hit."""
    init_wallet_db(db_path)
    filled_msgs: list[str] = []
    with wallet_conn(db_path) as conn:
        pending = conn.execute("SELECT * FROM orders WHERE status = 'PENDING' ORDER BY id ASC").fetchall()
        for row in pending:
            tk = str(row["yf_ticker"])
            q = quotes.get(tk)
            if not q:
                continue
            lp = float(q["price"])
            lim = float(row["limit_price"] or 0.0)
            side = str(row["side"])
            if (side == "BUY" and lp <= lim) or (side == "SELL" and lp >= lim):
                ok, msg, trade_pnl = _execute_fill(
                    conn,
                    symbol=str(row["symbol"]),
                    company_name=str(row["company_name"]),
                    yf_ticker=tk,
                    side=side,
                    qty=int(row["qty"]),
                    fill_price=lp,
                )
                if ok:
                    conn.execute(
                        """
                        UPDATE orders
                        SET status = 'EXECUTED', executed_price = ?, total_value = ?, realized_pnl = ?,
                            updated_at = ?, notes = ?
                        WHERE id = ?
                        """,
                        (
                            round(lp, 2),
                            round(lp * int(row["qty"]), 2),
                            trade_pnl,
                            _local_now(),
                            f"Auto-filled: live ₹{lp:,.2f} hit limit ₹{lim:,.2f}",
                            int(row["id"]),
                        ),
                    )
                    filled_msgs.append(msg)
    return filled_msgs


def compute_trading_indicators(hist_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute trendlines, RSI, MACD, Bollinger Bands, crossover markers, and buy/sell prediction."""
    if hist_df is None or hist_df.empty or len(hist_df) < 30:
        return pd.DataFrame(), {
            "verdict": "HOLD",
            "score": 50,
            "summary": "Insufficient price history to compute indicators.",
            "signals": [],
        }

    df = hist_df.copy().reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df["date"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
    close = pd.to_numeric(df["Close"], errors="coerce")
    vol = pd.to_numeric(df.get("Volume", 0), errors="coerce").fillna(0)

    df["Close"] = close.round(2)
    df["Volume"] = vol
    df["EMA 20"] = close.ewm(span=20, adjust=False).mean().round(2)
    df["DMA 50"] = close.rolling(50).mean().round(2)
    df["DMA 200"] = close.rolling(200).mean().round(2)

    # Bollinger Bands (20, 2)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df["BB Upper"] = (bb_mid + 2.0 * bb_std).round(2)
    df["BB Lower"] = (bb_mid - 2.0 * bb_std).round(2)

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    df["RSI"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).round(2)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = (ema12 - ema26).round(3)
    df["MACD Signal"] = df["MACD"].ewm(span=9, adjust=False).mean().round(3)
    df["MACD Hist"] = (df["MACD"] - df["MACD Signal"]).round(3)

    # Historical buy/sell crossover markers (EMA 20 crossing DMA 50)
    cross_up = (df["EMA 20"] > df["DMA 50"]) & (df["EMA 20"].shift(1) <= df["DMA 50"].shift(1))
    cross_dn = (df["EMA 20"] < df["DMA 50"]) & (df["EMA 20"].shift(1) >= df["DMA 50"].shift(1))
    df["Buy Signal"] = np.where(cross_up, df["Close"], np.nan)
    df["Sell Signal"] = np.where(cross_dn, df["Close"], np.nan)

    # Latest snapshot scoring
    last = df.iloc[-1]
    prev = df.iloc[-2]
    last_close = float(last["Close"])
    ema20 = float(last["EMA 20"])
    dma50 = float(last["DMA 50"]) if pd.notna(last["DMA 50"]) else ema20
    dma200 = float(last["DMA 200"]) if pd.notna(last["DMA 200"]) else dma50
    rsi = float(last["RSI"])
    macd = float(last["MACD"])
    macd_sig = float(last["MACD Signal"])
    prev_macd = float(prev["MACD"])
    prev_macd_sig = float(prev["MACD Signal"])
    bb_up = float(last["BB Upper"]) if pd.notna(last["BB Upper"]) else last_close * 1.05
    bb_lo = float(last["BB Lower"]) if pd.notna(last["BB Lower"]) else last_close * 0.95
    avg_vol20 = float(df["Volume"].tail(20).mean()) or 1.0
    vol_ratio = float(last["Volume"]) / avg_vol20

    signals: list[dict[str, str]] = []
    score = 50

    # 1. Trendline (Price vs EMA 20 & DMA 50)
    if last_close > ema20 and ema20 > dma50:
        score += 15
        signals.append({
            "Indicator": "Trendline (EMA 20 / DMA 50)",
            "Value": f"Price ₹{last_close:,.2f} > EMA20 ₹{ema20:,.2f} > DMA50 ₹{dma50:,.2f}",
            "Signal": "▲ Bullish",
            "Reason": "Strong upward trendline alignment",
        })
    elif last_close < ema20 and ema20 < dma50:
        score -= 15
        signals.append({
            "Indicator": "Trendline (EMA 20 / DMA 50)",
            "Value": f"Price ₹{last_close:,.2f} < EMA20 ₹{ema20:,.2f} < DMA50 ₹{dma50:,.2f}",
            "Signal": "▼ Bearish",
            "Reason": "Downward trendline resistance below moving averages",
        })
    else:
        signals.append({
            "Indicator": "Trendline (EMA 20 / DMA 50)",
            "Value": f"Price ₹{last_close:,.2f} · EMA20 ₹{ema20:,.2f} · DMA50 ₹{dma50:,.2f}",
            "Signal": "— Neutral",
            "Reason": "Consolidating / mixed trendline",
        })

    # 2. Long-term (DMA 200)
    if last_close > dma200:
        score += 10
        signals.append({
            "Indicator": "200-day Trendline",
            "Value": f"₹{dma200:,.2f} ({(last_close - dma200) / max(1e-6, dma200) * 100:+.1f}%)",
            "Signal": "▲ Bullish",
            "Reason": "Trading above long-term support",
        })
    else:
        score -= 10
        signals.append({
            "Indicator": "200-day Trendline",
            "Value": f"₹{dma200:,.2f} ({(last_close - dma200) / max(1e-6, dma200) * 100:+.1f}%)",
            "Signal": "▼ Bearish",
            "Reason": "Trading below long-term 200 DMA",
        })

    # 3. RSI (14)
    if rsi < 30:
        score += 15
        signals.append({
            "Indicator": "RSI (14)",
            "Value": f"{rsi:.1f}",
            "Signal": "▲ Bullish",
            "Reason": "Oversold zone — rebound / buy setup",
        })
    elif rsi > 70:
        score -= 15
        signals.append({
            "Indicator": "RSI (14)",
            "Value": f"{rsi:.1f}",
            "Signal": "▼ Bearish",
            "Reason": "Overbought zone — pullback / sell risk",
        })
    elif 50 <= rsi <= 65:
        score += 5
        signals.append({
            "Indicator": "RSI (14)",
            "Value": f"{rsi:.1f}",
            "Signal": "▲ Bullish",
            "Reason": "Healthy upward momentum",
        })
    else:
        signals.append({
            "Indicator": "RSI (14)",
            "Value": f"{rsi:.1f}",
            "Signal": "— Neutral",
            "Reason": "Balanced momentum range",
        })

    # 4. MACD (12, 26, 9)
    if macd > macd_sig and prev_macd <= prev_macd_sig:
        score += 15
        signals.append({
            "Indicator": "MACD (12, 26, 9)",
            "Value": f"{macd:.2f} vs Sig {macd_sig:.2f}",
            "Signal": "▲ Bullish",
            "Reason": "Fresh bullish MACD crossover",
        })
    elif macd < macd_sig and prev_macd >= prev_macd_sig:
        score -= 15
        signals.append({
            "Indicator": "MACD (12, 26, 9)",
            "Value": f"{macd:.2f} vs Sig {macd_sig:.2f}",
            "Signal": "▼ Bearish",
            "Reason": "Fresh bearish MACD crossover",
        })
    elif macd > macd_sig:
        score += 7
        signals.append({
            "Indicator": "MACD (12, 26, 9)",
            "Value": f"{macd:.2f} vs Sig {macd_sig:.2f}",
            "Signal": "▲ Bullish",
            "Reason": "MACD above signal line",
        })
    else:
        score -= 7
        signals.append({
            "Indicator": "MACD (12, 26, 9)",
            "Value": f"{macd:.2f} vs Sig {macd_sig:.2f}",
            "Signal": "▼ Bearish",
            "Reason": "MACD below signal line",
        })

    # 5. Bollinger Bands (20, 2)
    if last_close <= bb_lo * 1.015:
        score += 8
        signals.append({
            "Indicator": "Bollinger Bands (20, 2)",
            "Value": f"Lower ₹{bb_lo:,.2f} · Upper ₹{bb_up:,.2f}",
            "Signal": "▲ Bullish",
            "Reason": "Near lower band support",
        })
    elif last_close >= bb_up * 0.985:
        score -= 8
        signals.append({
            "Indicator": "Bollinger Bands (20, 2)",
            "Value": f"Lower ₹{bb_lo:,.2f} · Upper ₹{bb_up:,.2f}",
            "Signal": "▼ Bearish",
            "Reason": "Near upper band resistance",
        })
    else:
        signals.append({
            "Indicator": "Bollinger Bands (20, 2)",
            "Value": f"Lower ₹{bb_lo:,.2f} · Upper ₹{bb_up:,.2f}",
            "Signal": "— Neutral",
            "Reason": "Trading inside mid-band channel",
        })

    # 6. Volume conviction
    if vol_ratio >= 1.3 and last_close >= float(prev["Close"]):
        score += 5
        signals.append({
            "Indicator": "Volume Conviction",
            "Value": f"{vol_ratio:.2f}x 20D avg",
            "Signal": "▲ Bullish",
            "Reason": "Strong buying volume expansion",
        })
    elif vol_ratio >= 1.3 and last_close < float(prev["Close"]):
        score -= 5
        signals.append({
            "Indicator": "Volume Conviction",
            "Value": f"{vol_ratio:.2f}x 20D avg",
            "Signal": "▼ Bearish",
            "Reason": "Heavy selling volume expansion",
        })
    else:
        signals.append({
            "Indicator": "Volume Conviction",
            "Value": f"{vol_ratio:.2f}x 20D avg",
            "Signal": "— Neutral",
            "Reason": "Normal daily volume",
        })

    score = max(0, min(100, int(round(score))))
    if score >= 75:
        verdict = "STRONG BUY"
        summary = "Multiple trendlines and momentum indicators align strongly upward."
    elif score >= 60:
        verdict = "BUY"
        summary = "Overall bias leans bullish with supportive trend or momentum."
    elif score <= 25:
        verdict = "STRONG SELL"
        summary = "Multiple trendlines and momentum indicators show strong downside pressure."
    elif score <= 40:
        verdict = "SELL"
        summary = "Overall bias leans bearish; consider caution or booking profits."
    else:
        verdict = "HOLD"
        summary = "Mixed indicator signals; wait for a clearer breakout or breakdown."

    return df, {
        "verdict": verdict,
        "score": score,
        "summary": summary,
        "signals": signals,
        "last_close": round(last_close, 2),
        "ema20": round(ema20, 2),
        "dma50": round(dma50, 2),
        "dma200": round(dma200, 2),
        "rsi": round(rsi, 1),
        "macd": round(macd, 2),
        "bb_upper": round(bb_up, 2),
        "bb_lower": round(bb_lo, 2),
        "support_est": round(min(bb_lo, dma50), 2),
        "resistance_est": round(max(bb_up, float(df["Close"].tail(60).max())), 2),
    }
