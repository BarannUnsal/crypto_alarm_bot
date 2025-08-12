#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Binance Momentum Alerts — Async + Retry/Backoff + Multi‑Timeframe + HHV/LLV Breakout + ATR Guard
Long & Short Signals • Telegram Alerts • CSV Logging

Highlights
- Async I/O with aiohttp (fast concurrent klines)
- Robust retry with exponential backoff + jitter
- Multi‑timeframe confirmation (LTF aligned with HTF trend)
- LONG: HHV(N) breakout; SHORT: LLV(N) breakdown
- ATR(14) over‑extension guard (|close‑EMA9| <= k * ATR)
- Wilder RSI (RMA) for stability
- Telegram alerts + cooldown per (symbol, direction)
- CSV log of all alerts

Default parameters (slightly relaxed):
- min_rsi = 52.0
- min_vr = 1.1
- hhv_n  = 10
- atr_mult = 1.0
- cooldown_mins = 10

Usage examples
  pip install aiohttp requests pandas numpy python-dateutil
  export TELEGRAM_BOT_TOKEN="123:abc"; export TELEGRAM_CHAT_ID="987654321"
  python main.py --telegram --loop 30
  # More signals:
  python main.py --telegram --min-rsi 50 --min-vr 1.0 --hhv 10 --atr-mult 1.2 --loop 15

Notes
- Public endpoints only; respect Binance rate limits. Reduce --max-conns if you see many 429s.
- Prefer ENV for secrets; CLI also supported.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import numpy as np
import pandas as pd

BINANCE_API = "https://api.binance.com"

# ----------------------------- Time & Retry -----------------------------

def now_utc() -> datetime:
    return datetime.now(timezone.utc)

async def async_backoff_retry(coro_func, *args, retries: int = 4, base_delay: float = 0.5, **kwargs):
    """Retry an async function with exponential backoff + jitter."""
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            return await coro_func(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            last_exc = e
            delay = base_delay * (2 ** attempt) * (1 + 0.2 * np.random.rand())
            await asyncio.sleep(delay)
    raise last_exc if last_exc else RuntimeError("async_backoff_retry exhausted")

# ----------------------------- HTTP calls -----------------------------

async def fetch_json(session: aiohttp.ClientSession, url: str, params: Optional[Dict[str, Any]] = None, timeout_s: int = 20) -> Any:
    async with session.get(url, params=params, timeout=timeout_s) as r:
        if r.status >= 400:
            text = await r.text()
            raise RuntimeError(f"HTTP {r.status} {url} {text[:200]}")
        return await r.json()

async def get_exchange_info(session: aiohttp.ClientSession) -> Dict[str, Any]:
    return await async_backoff_retry(fetch_json, session, f"{BINANCE_API}/api/v3/exchangeInfo", timeout_s=25)

async def get_24h_tickers(session: aiohttp.ClientSession) -> pd.DataFrame:
    data = await async_backoff_retry(fetch_json, session, f"{BINANCE_API}/api/v3/ticker/24hr", timeout_s=30)
    df = pd.DataFrame(data)
    df = df[df["symbol"].str.endswith("USDT")].copy()
    for col in ["lastPrice","priceChangePercent","quoteVolume","volume","highPrice","lowPrice"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

async def get_usdt_symbols(session: aiohttp.ClientSession) -> List[str]:
    exinfo = await get_exchange_info(session)
    syms: List[str] = []
    for s in exinfo.get("symbols", []):
        if s.get("status") == "TRADING" and s.get("quoteAsset") == "USDT" and s.get("isSpotTradingAllowed"):
            symbol = s.get("symbol")
            if not symbol:
                continue
            if any(bad in symbol for bad in ["DOWNUSDT","UPUSDT","BULLUSDT","BEARUSDT","5SUSDT","5LUSDT"]):
                continue
            syms.append(symbol)
    return syms

async def fetch_klines_raw(session: aiohttp.ClientSession, symbol: str, interval: str = "5m", limit: int = 500) -> List[List[Any]]:
    url = f"{BINANCE_API}/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    j = await fetch_json(session, url, params=params, timeout_s=30)
    if isinstance(j, dict) and j.get("code"):
        raise RuntimeError(f"Klines error for {symbol}: {j}")
    return j

async def fetch_klines(session: aiohttp.ClientSession, symbol: str, interval: str, limit: int) -> pd.DataFrame:
    j = await async_backoff_retry(fetch_klines_raw, session, symbol, interval, limit)
    cols = [
        "open_time","open","high","low","close","volume",
        "close_time","qav","trades","taker_base","taker_quote","ignore",
    ]
    df = pd.DataFrame(j, columns=cols)
    for c in ["open","high","low","close","volume","qav","taker_base","taker_quote"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    df.set_index("close_time", inplace=True)
    return df

# ----------------------------- Indicators -----------------------------

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def rma(series: pd.Series, length: int) -> pd.Series:
    alpha = 1 / length
    return series.ewm(alpha=alpha, adjust=False).mean()

def rsi_wilder(close: pd.Series, length: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    au = rma(up, length)
    ad = rma(dn, length)
    rs = au / ad.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return rma(tr, length)

def hhv(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length).max()

def llv(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length).min()

def rising(series: pd.Series, bars: int = 3) -> bool:
    s = series.dropna().tail(bars)
    if len(s) < bars:
        return False
    return all(np.diff(s.values) > 0)

# ----------------------------- Alerts -----------------------------

def beep():
    try:
        import winsound
        winsound.Beep(1000, 220)
    except Exception:
        print("\a", end="", flush=True)

def send_telegram(msg: str, bot_token: str, chat_id: str):
    if not bot_token or not chat_id:
        return
    import requests  # local import to avoid global dependency
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": msg, "disable_notification": False}
    try:
        requests.post(url, json=payload, timeout=5)
    except Exception as e:  # noqa: BLE001
        print(f"[telegram warn] {e}", file=sys.stderr)

# ----------------------------- Core scan logic -----------------------------

@dataclass
class Args:
    top: int
    interval: str
    htf_interval: str
    limit: int
    min_vr: float
    min_rsi: float
    loop: int
    cooldown_mins: int
    beep: bool
    telegram: bool
    bot_token: str
    chat_id: str
    hhv_n: int
    atr_mult: float
    max_conns: int

async def scan_once(args: Args, session: aiohttp.ClientSession, last_alert_time: Dict[str, datetime]) -> pd.DataFrame:
    # Universe selection
    tick = await get_24h_tickers(session)
    usdt_syms = set(await get_usdt_symbols(session))
    tick = tick[tick["symbol"].isin(usdt_syms)].copy()
    tick = tick.sort_values("quoteVolume", ascending=False).head(args.top)
    symbols = tick["symbol"].tolist()

    # Fetch klines concurrently for LTF and HTF
    sem = asyncio.Semaphore(args.max_conns)

    async def fetch_both(sym: str) -> Tuple[str, Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[Exception]]:
        async with sem:
            try:
                ltf = await fetch_klines(session, sym, args.interval, args.limit)
                htf = await fetch_klines(session, sym, args.htf_interval, args.limit)
                return sym, ltf, htf, None
            except Exception as e:  # noqa: BLE001
                return sym, None, None, e

    results = await asyncio.gather(*(fetch_both(s) for s in symbols))

    rows: List[Dict[str, Any]] = []
    now = now_utc()
    cooldown = timedelta(minutes=args.cooldown_mins)

    for sym, ltf, htf, err in results:
        if err is not None:
            print(f"[warn] {sym}: {err}", file=sys.stderr)
            continue
        if ltf is None or htf is None:
            continue
        try:
            if len(ltf) < 60 or len(htf) < 30:
                continue

            # LTF indicators
            close_l = ltf["close"]
            vol_l = ltf["volume"]
            ltf["EMA9"] = ema(close_l, 9)
            ltf["EMA20"] = ema(close_l, 20)
            ltf["RSI"] = rsi_wilder(close_l, 14)
            ltf["vol_ma20"] = vol_l.rolling(20).mean()
            ltf["vol_ratio"] = ltf["volume"] / ltf["vol_ma20"]
            ltf["ATR14"] = atr(ltf, 14)
            ltf["HHV"] = hhv(ltf["high"], args.hhv_n)
            ltf["LLV"] = llv(ltf["low"], args.hhv_n)

            last_l = ltf.iloc[-1]

            # HTF indicators (trend alignment)
            close_h = htf["close"]
            htf["EMA9"] = ema(close_h, 9)
            htf["EMA20"] = ema(close_h, 20)
            last_h = htf.iloc[-1]

            # LONG conditions
            is_trend_up = bool(last_h["EMA9"] > last_h["EMA20"])  # HTF trend
            is_breakout_hhv = bool(last_l["close"] > ltf["HHV"].iloc[-2])  # above prior HHV(N)
            rsi_long_ok = bool(last_l["RSI"] >= args.min_rsi and rising(ltf["RSI"], 3))
            vr_ok = bool(last_l["vol_ratio"] >= args.min_vr)
            ema_stack_up = bool(last_l["EMA9"] > last_l["EMA20"] and last_l["close"] > last_l["EMA9"])  # LTF structure
            dist = abs(float(last_l["close"]) - float(last_l["EMA9"]))
            atr_ok = bool(dist <= args.atr_mult * float(last_l["ATR14"]))
            long_ok = is_trend_up and is_breakout_hhv and rsi_long_ok and vr_ok and ema_stack_up and atr_ok

            # SHORT conditions
            is_trend_down = bool(last_h["EMA9"] < last_h["EMA20"])  # HTF downtrend
            is_breakdown_llv = bool(last_l["close"] < ltf["LLV"].iloc[-2])  # below prior LLV(N)
            rsi_short_ok = bool(last_l["RSI"] <= (100 - args.min_rsi) and not rising(ltf["RSI"], 3))
            ema_stack_down = bool(last_l["EMA9"] < last_l["EMA20"] and last_l["close"] < last_l["EMA9"])  # LTF down structure
            short_ok = is_trend_down and is_breakdown_llv and rsi_short_ok and vr_ok and ema_stack_down and atr_ok

            # Decide signal
            if long_ok and not short_ok:
                signal = "BUY"
            elif short_ok and not long_ok:
                signal = "SELL"
            elif long_ok and short_ok:
                # Extremely rare; prefer no-conflict by choosing the stronger score later
                signal = "WATCH"
            else:
                signal = "WATCH"

            row = {
                "symbol": sym,
                "close": float(last_l["close"]),
                "EMA9": float(last_l["EMA9"]),
                "EMA20": float(last_l["EMA20"]),
                "RSI": float(last_l["RSI"]),
                "vol_ratio": float(last_l["vol_ratio"]),
                "ATR14": float(last_l["ATR14"]),
                "HHV": float(ltf["HHV"].iloc[-2]) if not math.isnan(ltf["HHV"].iloc[-2]) else float("nan"),
                "LLV": float(ltf["LLV"].iloc[-2]) if not math.isnan(ltf["LLV"].iloc[-2]) else float("nan"),
                "trend_up": is_trend_up,
                "trend_down": is_trend_down,
                "atr_ok": atr_ok,
                "signal": signal,
            }

            # Priority score (direction-aware)
            if signal == "BUY":
                gap_bp = (row["EMA9"] - row["EMA20"]) / max(row["close"], 1e-9) * 10000
                rsi_excess = max(row["RSI"] - args.min_rsi, 0)
                volw = (row["vol_ratio"] - args.min_vr) * 12
                breakout_bonus = 10.0 if is_breakout_hhv else 0.0
                trend_bonus = 6.0 if is_trend_up else 0.0
                atr_bonus = 4.0 if atr_ok else 0.0
                score = gap_bp + rsi_excess + volw + breakout_bonus + trend_bonus + atr_bonus
            elif signal == "SELL":
                gap_bp = (row["EMA20"] - row["EMA9"]) / max(row["close"], 1e-9) * 10000
                rsi_excess = max((100 - args.min_rsi) - row["RSI"], 0)
                volw = (row["vol_ratio"] - args.min_vr) * 12
                breakdown_bonus = 10.0 if is_breakdown_llv else 0.0
                trend_bonus = 6.0 if is_trend_down else 0.0
                atr_bonus = 4.0 if atr_ok else 0.0
                score = gap_bp + rsi_excess + volw + breakdown_bonus + trend_bonus + atr_bonus
            else:
                score = 0.0
            row["score"] = float(score)

            rows.append(row)

            # Alerting with cooldown per (symbol, direction)
            if signal in ("BUY", "SELL"):
                key = f"{sym}:{signal}"
                last_t = last_alert_time.get(key)
                if (last_t is None) or (now - last_t >= cooldown):
                    ts = now.strftime("%Y-%m-%d %H:%M:%S UTC")
                    if signal == "BUY":
                        alert_msg = (
                            f"🚨 ALARM (LONG): {sym}\n"
                            f"Fiyat: {row['close']:.6f}\n"
                            f"RSI: {row['RSI']:.2f} | VR: {row['vol_ratio']:.2f}\n"
                            f"EMA9: {row['EMA9']:.6f} | EMA20: {row['EMA20']:.6f}\n"
                            f"HHV{args.hhv_n}: {row['HHV']:.6f} | ATR14: {row['ATR14']:.6f} | ATR OK: {row['atr_ok']}\n"
                            f"HTF({args.htf_interval}) Trend Up: {row['trend_up']}"
                        )
                    else:
                        alert_msg = (
                            f"⚠️ ALARM (SHORT): {sym}\n"
                            f"Fiyat: {row['close']:.6f}\n"
                            f"RSI: {row['RSI']:.2f} | VR: {row['vol_ratio']:.2f}\n"
                            f"EMA9: {row['EMA9']:.6f} | EMA20: {row['EMA20']:.6f}\n"
                            f"LLV{args.hhv_n}: {row['LLV']:.6f} | ATR14: {row['ATR14']:.6f} | ATR OK: {row['atr_ok']}\n"
                            f"HTF({args.htf_interval}) Trend Down: {row['trend_down']}"
                        )
                    if args.beep:
                        beep()
                    print(f"[ALERT {ts}] {alert_msg.replace(chr(10),' | ')}")
                    if args.telegram:
                        send_telegram(alert_msg, bot_token=args.bot_token, chat_id=args.chat_id)
                    # CSV log
                    try:
                        import csv
                        fn = "alerts_log.csv"
                        write_header = not os.path.exists(fn)
                        with open(fn, "a", newline="") as f:
                            w = csv.writer(f)
                            if write_header:
                                w.writerow([
                                    "ts_utc","symbol","signal","close","RSI","vol_ratio","EMA9","EMA20","HHV","LLV","ATR14","htf","trend_up","trend_down"
                                ])
                            w.writerow([
                                ts, sym, signal, row['close'], row['RSI'], row['vol_ratio'], row['EMA9'], row['EMA20'], row['HHV'], row['LLV'], row['ATR14'], args.htf_interval, row['trend_up'], row['trend_down']
                            ])
                    except Exception as e:  # noqa: BLE001
                        print(f"[log warn] {e}", file=sys.stderr)
                    last_alert_time[key] = now

        except Exception as e:  # noqa: BLE001
            print(f"[warn] compute {sym}: {e}", file=sys.stderr)
            continue

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["signal","score"], ascending=[False, False]).reset_index(drop=True)
        for c in ["close","EMA9","EMA20","ATR14","HHV","LLV"]:
            out[c] = out[c].round(6)
        out["RSI"] = out["RSI"].round(2)
        out["vol_ratio"] = out["vol_ratio"].round(2)
    return out

# ----------------------------- CLI & main loop -----------------------------

def parse_args() -> "Args":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=120)
    ap.add_argument("--interval", type=str, default="5m", help="Lower timeframe (LTF)")
    ap.add_argument("--htf-interval", type=str, default="15m", help="Higher timeframe (HTF) for trend alignment")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--min-vr", type=float, default=1.1)
    ap.add_argument("--min-rsi", type=float, default=52.0)
    ap.add_argument("--loop", type=int, default=30, help="Seconds between scans (0 = run once)")
    ap.add_argument("--cooldown-mins", type=int, default=10, help="Per‑symbol minimum alert interval (minutes)")
    ap.add_argument("--beep", action="store_true", help="Terminal beep on alert")
    ap.add_argument("--telegram", action="store_true", help="Also send Telegram message")
    ap.add_argument("--bot-token", type=str, default=os.getenv("TELEGRAM_BOT_TOKEN", ""))
    ap.add_argument("--chat-id", type=str, default=os.getenv("TELEGRAM_CHAT_ID", ""))
    ap.add_argument("--hhv", dest="hhv_n", type=int, default=10, help="Lookback for HHV/LLV breakout window (bars)")
    ap.add_argument("--atr-mult", type=float, default=1.0, help="Max |close-EMA9| allowed as k * ATR14")
    ap.add_argument("--max-conns", type=int, default=80, help="Max concurrent HTTP connections")
    ns = ap.parse_args()
    return Args(
        top=ns.top,
        interval=ns.interval,
        htf_interval=ns.htf_interval,
        limit=ns.limit,
        min_vr=ns.min_vr,
        min_rsi=ns.min_rsi,
        loop=ns.loop,
        cooldown_mins=ns.cooldown_mins,
        beep=ns.beep,
        telegram=ns.telegram,
        bot_token=ns.bot_token,
        chat_id=ns.chat_id,
        hhv_n=ns.hhv_n,
        atr_mult=ns.atr_mult,
        max_conns=ns.max_conns,
    )

async def async_main(args: Args):
    if args.telegram and (not args.bot_token or not args.chat_id):
        print("[warn] Telegram aktif ama --bot-token / --chat-id (veya env) set edilmemiş. Telegram kapalı devam ediyorum.", file=sys.stderr)
        args.telegram = False

    last_alert_time: Dict[str, datetime] = {}

    conn = aiohttp.TCPConnector(limit=args.max_conns)
    timeout = aiohttp.ClientTimeout(total=60)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        while True:
            start = time.perf_counter()
            table = await scan_once(args, session=session, last_alert_time=last_alert_time)
            dur = time.perf_counter() - start
            if table is not None and not table.empty:
                print(table.head(30).to_string(index=False))
            else:
                print("No matches right now. Waiting for fresh momentum…")
            print(f"[loop] {dur:.2f}s, symbols={args.top}")
            if args.loop <= 0:
                break
            await asyncio.sleep(args.loop)

def main():
    try:
        args = parse_args()
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        print("Interrupted. Bye.")

if __name__ == "__main__":
    main()
