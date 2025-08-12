#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Binance Momentum Alerts — Spot/REST + WS • Async • Backoff • Multi-TF • HHV/LLV • ATR
Pro Mode: EMA50/200 • MACD • BB Squeeze • Daily VWAP • Liquidity Filter • ADX • Supertrend • Keltner • OBV • CMF
Add-ons: Stable Exclude • Relative Strength (RS_PCTL) • Regime-Adaptive Thresholds • VWAP Penalty • Anomaly Boost
Priority Alerts • Near-Breakout • Telegram • CSV
WS Lite: OrderBook Imbalance (bookTicker) • Tick-Anomaly (aggTrade) • Auto-reconnect

Quick start
  pip install aiohttp requests pandas numpy python-dateutil
  export TELEGRAM_BOT_TOKEN="123:abc"; export TELEGRAM_CHAT_ID="987654321"
  python main.py --telegram --loop 30 --pro-mode --near-alerts --exclude-stables --rs-min-pctl 65 --priority-threshold 25 \
                 --use-obi-filter --obi-limit 25 --obi-min 6 --use-tick-anom --tick-window 60 --tick-z 3.0
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import numpy as np
import pandas as pd

BINANCE_API = "https://api.binance.com"
BINANCE_WS = "wss://stream.binance.com:9443/stream?streams="  # multiplex

# ----------------------------- Time & Retry -----------------------------

def now_utc() -> datetime:
    return datetime.now(timezone.utc)

async def async_backoff_retry(coro_func, *args, retries: int = 4, base_delay: float = 0.5, **kwargs):
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            return await coro_func(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            last_exc = e
            delay = base_delay * (2 ** attempt) * (1 + 0.25 * np.random.rand())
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
    for col in ["lastPrice","priceChangePercent","quoteVolume","volume","highPrice","lowPrice"]:
        if col in df:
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

def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()

def rma(series: pd.Series, length: int) -> pd.Series:
    alpha = 1 / max(length, 1)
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
    high = df["high"]; low = df["low"]; close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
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

def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = ema(close, fast); ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    mid = sma(close, n); std = close.rolling(n).std(ddof=0)
    upper = mid + k * std; lower = mid - k * std
    bandwidth = (upper - lower) / mid.replace(0, np.nan)
    return upper, mid, lower, bandwidth

def vwap_daily(df: pd.DataFrame) -> float:
    if df.empty:
        return float("nan")
    last_ts = df.index[-1]
    day_start = pd.Timestamp(year=last_ts.year, month=last_ts.month, day=last_ts.day, tz="UTC")
    dfd = df.loc[day_start:]
    if dfd.empty:
        return float("nan")
    tp = (dfd["high"] + dfd["low"] + dfd["close"]) / 3.0
    cum_q = (tp * dfd["volume"]).cumsum()
    cum_v = dfd["volume"].cumsum().replace(0, np.nan)
    return float((cum_q / cum_v).iloc[-1])

def adx(df: pd.DataFrame, length: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff(); dn = -low.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = rma(tr, length)
    plus_di = 100 * rma(pd.Series(plus_dm, index=df.index), length) / atr14.replace(0, np.nan)
    minus_di = 100 * rma(pd.Series(minus_dm, index=df.index), length) / atr14.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = rma(dx, length)
    return plus_di, minus_di, adx_val

def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> Tuple[pd.Series, pd.Series]:
    atrn = atr(df, period)
    hl2 = (df["high"] + df["low"]) / 2.0
    upperband = hl2 + multiplier * atrn
    lowerband = hl2 - multiplier * atrn
    st = pd.Series(index=df.index, dtype="float64")
    dir_up = pd.Series(index=df.index, dtype="bool")
    st.iloc[0] = upperband.iloc[0]; dir_up.iloc[0] = True
    for i in range(1, len(df)):
        prev = st.iloc[i-1]
        if df["close"].iloc[i] > prev:
            st.iloc[i] = max(lowerband.iloc[i], prev); dir_up.iloc[i] = True
        else:
            st.iloc[i] = min(upperband.iloc[i], prev); dir_up.iloc[i] = False
    return dir_up, st

def keltner(df: pd.DataFrame, ema_len: int = 20, atr_len: int = 20, mult: float = 1.5) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid = ema(df["close"], ema_len); atrn = atr(df, atr_len)
    upper = mid + mult * atrn; lower = mid - mult * atrn
    return upper, mid, lower

def obv(df: pd.DataFrame) -> pd.Series:
    close = df["close"].values; vol = df["volume"].values
    out = np.zeros(len(close))
    for i in range(1, len(close)):
        if close[i] > close[i-1]: out[i] = out[i-1] + vol[i]
        elif close[i] < close[i-1]: out[i] = out[i-1] - vol[i]
        else: out[i] = out[i-1]
    return pd.Series(out, index=df.index)

def cmf(df: pd.DataFrame, length: int = 20) -> pd.Series:
    mfm = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / (df["high"] - df["low"]).replace(0, np.nan)
    mfv = mfm * df["volume"]
    return mfv.rolling(length).sum() / df["volume"].rolling(length).sum().replace(0, np.nan)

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
    import requests
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": msg, "disable_notification": False}
    try:
        requests.post(url, json=payload, timeout=5)
    except Exception as e:  # noqa: BLE001
        print(f"[telegram warn] {e}", file=sys.stderr)

# ----------------------------- WS Lite (OBI + Tick Anomaly) -----------------------------

class WSState:
    """Paylaşılan WS durumları; thread-safe gerekmiyor (aynı loop)."""
    def __init__(self):
        self.obi: Dict[str, float] = {}          # symbol -> OBI % (top of book)
        self.tick_z_now: Dict[str, float] = {}   # symbol -> anlık z-score
        self.tick_flag: Dict[str, bool] = {}     # symbol -> anomaly bool
        self._price_win: Dict[str, deque] = {}
        self._size_win: Dict[str, deque] = {}
        self._last_price: Dict[str, float] = {}
        self._last_ts_ms: Dict[str, int] = {}

    def update_bookticker(self, sym: str, bid_q: float, ask_q: float):
        den = bid_q + ask_q
        if den <= 0:
            return
        obi = (bid_q - ask_q) / den * 100.0
        self.obi[sym] = float(obi)

    def update_aggtrade(self, sym: str, price: float, qty: float, ts_ms: int, win:int, z_th: float, min_notional: float):
        notional = price * qty
        if notional < min_notional:
            return  # küçükleri yoksay

        pr_win = self._price_win.setdefault(sym, deque(maxlen=win))
        sz_win = self._size_win.setdefault(sym, deque(maxlen=win))

        # returns: log-return vs. önceki kabul
        last_p = self._last_price.get(sym)
        if last_p is not None and last_p > 0:
            ret = math.log(price / last_p)
            pr_win.append(ret)
        self._last_price[sym] = price
        sz_win.append(qty)

        # z-score hesap
        def zscore(arr: deque) -> float:
            if len(arr) < max(10, win//4):
                return 0.0
            a = np.array(arr, dtype=float)
            mu = a.mean()
            sd = a.std(ddof=1) if len(a) > 1 else 0.0
            if sd <= 0:
                return 0.0
            return float((a[-1] - mu) / sd)

        z_ret = zscore(pr_win)
        z_sz  = zscore(sz_win)
        z_now = max(abs(z_ret), abs(z_sz))
        self.tick_z_now[sym] = z_now
        self.tick_flag[sym] = bool(z_now >= z_th)
        self._last_ts_ms[sym] = ts_ms

async def ws_consume(url: str, on_msg):
    """Tek WS bağlantısı tüketicisi."""
    backoff = 0.8
    while True:
        try:
            async with aiohttp.ClientSession() as s:
                async with s.ws_connect(url, heartbeat=45) as ws:
                    async for m in ws:
                        if m.type == aiohttp.WSMsgType.TEXT:
                            await on_msg(m.json(loads=None))
                        elif m.type == aiohttp.WSMsgType.ERROR:
                            break
            backoff = 0.8
        except Exception:
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.8, 15.0)

async def start_ws_lite(symbols: List[str], state: WSState, use_obi: bool, use_tick: bool, ws_max: int, tick_win:int, tick_z:float, tick_min_notional: float):
    """Seçilen semboller için multiplex WS açar."""
    streams = []
    sel = [s.lower() for s in symbols[:ws_max]]
    if use_obi:
        streams += [f"{s}@bookTicker" for s in sel]
    if use_tick:
        streams += [f"{s}@aggTrade" for s in sel]
    if not streams:
        return None  # WS yok

    url = BINANCE_WS + "/".join(streams)

    async def on_msg(j):
        try:
            data = j.get("data")
            if not data: 
                return
            st = data.get("e")
            if st == "bookTicker":
                sym = data.get("s","")
                bid_q = float(data.get("B","0"))  # best bid qty
                ask_q = float(data.get("A","0"))  # best ask qty
                state.update_bookticker(sym, bid_q, ask_q)
            elif st == "aggTrade":
                sym = data.get("s","")
                p = float(data.get("p","0")); q = float(data.get("q","0"))
                ts = int(data.get("T",0))
                state.update_aggtrade(sym, p, q, ts, tick_win, tick_z, tick_min_notional)
        except Exception:
            pass

    # ayrı task
    return asyncio.create_task(ws_consume(url, on_msg))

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
    use_ema200_trend: bool
    min_macd_hist: Optional[float]
    max_bbw: float
    max_vwap_dist_pct: float
    min_quote_vol: float
    # Pro
    pro_mode: bool
    pro_adx_len: int
    pro_adx_min: float
    pro_st_len: int
    pro_st_mult: float
    pro_kc_mult: float
    pro_cmf_len: int
    pro_cmf_min: float
    # Near breakout
    near_alerts: bool
    near_hhv_mult: float
    near_cooldown_mins: int
    # Universe/filters/scoring
    exclude_stables: bool
    rs_min_pctl: float
    priority_threshold: float
    universe_refresh_mins: int
    peg_bbw_max: float
    peg_atr_frac_max: float
    # WS Lite
    use_obi_filter: bool
    obi_limit: int
    obi_min: float
    use_tick_anom: bool
    tick_window: int
    tick_z: float
    tick_min_notional: float
    ws_max: int

# Universe cache
_last_universe_refresh: Optional[datetime] = None
_cached_symbols: List[str] = []
_cached_ticker_df: Optional[pd.DataFrame] = None

STABLE_PAT = re.compile(r"(?:^USDC|USD1|XUSD|FDUSD|TUSD|BUSD|USDP|USDS|USTC|^USDTUSDT|AEUR|EURI)")

def is_probably_stable_row(row: pd.Series, bbw_max: float, atr_frac_max: float) -> bool:
    try:
        close = float(row.get("lastPrice", np.nan))
        high = float(row.get("highPrice", np.nan))
        low  = float(row.get("lowPrice", np.nan))
        if not (np.isfinite(close) and np.isfinite(high) and np.isfinite(low) and close > 0):
            return False
        rng = max(high - low, 0.0)
        bbw = rng / close if close else 0.0
        atr_frac = rng / close if close else 0.0
        return (bbw <= bbw_max) and (atr_frac <= atr_frac_max)
    except Exception:
        return False

def approx_bars_for_1h(interval: str) -> int:
    m = {"1m":60,"3m":20,"5m":12,"15m":4,"30m":2,"1h":1}
    return m.get(interval, 12)

async def build_universe(args: Args, session: aiohttp.ClientSession) -> Tuple[List[str], pd.DataFrame]:
    global _last_universe_refresh, _cached_symbols, _cached_ticker_df
    refresh_needed = (_last_universe_refresh is None) or ((now_utc() - _last_universe_refresh) >= timedelta(minutes=args.universe_refresh_mins))
    if not refresh_needed and _cached_symbols and _cached_ticker_df is not None:
        return _cached_symbols, _cached_ticker_df.copy()

    tick = await get_24h_tickers(session)
    tick = tick[tick["symbol"].str.endswith("USDT")].copy()

    if args.exclude_stables:
        tick = tick[~tick["symbol"].str.contains(STABLE_PAT)].copy()

    for col in ["lastPrice","priceChangePercent","quoteVolume","volume","highPrice","lowPrice"]:
        if col in tick:
            tick[col] = pd.to_numeric(tick[col], errors="coerce")

    if args.exclude_stables:
        mask_peg = tick.apply(lambda r: is_probably_stable_row(r, args.peg_bbw_max, args.peg_atr_frac_max), axis=1)
        tick = tick[~mask_peg].copy()

    if args.min_quote_vol > 0:
        tick = tick[tick["quoteVolume"] >= args.min_quote_vol]

    tick = tick.sort_values("quoteVolume", ascending=False).head(max(args.top * 2, args.top + 50)).copy()

    syms_all = tick["symbol"].tolist()
    _last_universe_refresh = now_utc()
    _cached_symbols = syms_all
    _cached_ticker_df = tick.copy()
    return syms_all, tick

async def scan_once(args: Args, session: aiohttp.ClientSession, last_alert_time: Dict[str, datetime], ws_state: Optional[WSState]) -> pd.DataFrame:
    syms_all, tickdf = await build_universe(args, session)
    tickdf = tickdf.sort_values("quoteVolume", ascending=False).head(args.top).copy()
    symbols = tickdf["symbol"].tolist()
    usdt_syms = set(await get_usdt_symbols(session))
    symbols = [s for s in symbols if s in usdt_syms]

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

    adx_pool: List[float] = []
    volpool: List[float] = []
    rows: List[Dict[str, Any]] = []
    per_symbol_rows: Dict[str, Dict[str, Any]] = {}
    now = now_utc()
    cooldown = timedelta(minutes=args.cooldown_mins)
    rs_data: Dict[str, float] = {}

    for sym, ltf, htf, err in results:
        if err is not None or ltf is None or htf is None:
            if err is not None:
                print(f"[warn] {sym}: {err}", file=sys.stderr)
            continue
        try:
            if len(ltf) < 60 or len(htf) < 30:
                continue

            try:
                rs24 = tickdf.set_index("symbol")["priceChangePercent"].astype(float)
                rs_percent_map = (rs24.rank(pct=True) * 100.0).to_dict()
            except Exception:
                rs_percent_map = {}

            close_l = ltf["close"]; vol_l = ltf["volume"]
            ltf["EMA9"] = ema(close_l, 9); ltf["EMA20"] = ema(close_l, 20)
            ltf["EMA50"] = ema(close_l, 50); ltf["EMA200"] = ema(close_l, 200)
            ltf["RSI"] = rsi_wilder(close_l, 14)
            ltf["vol_ma20"] = vol_l.rolling(20).mean()
            ltf["vol_ratio"] = ltf["volume"] / ltf["vol_ma20"]
            ltf["ATR14"] = atr(ltf, 14)
            ltf["HHV"] = hhv(ltf["high"], args.hhv_n)
            ltf["LLV"] = llv(ltf["low"], args.hhv_n)
            macd_line, macd_sig, macd_hist = macd(close_l)
            ltf["MACD"], ltf["MACD_SIGNAL"], ltf["MACD_HIST"] = macd_line, macd_sig, macd_hist
            bb_u, bb_m, bb_l, bb_bw = bollinger(close_l)
            ltf["BB_U"], ltf["BB_M"], ltf["BB_L"], ltf["BB_BW"] = bb_u, bb_m, bb_l, bb_bw
            plus_di, minus_di, adx_val = adx(ltf, args.pro_adx_len)
            ltf["PLUS_DI"], ltf["MINUS_DI"], ltf["ADX"] = plus_di, minus_di, adx_val
            st_up, st_line = supertrend(ltf, args.pro_st_len, args.pro_st_mult)
            ltf["ST_UP"], ltf["ST_LINE"] = st_up, st_line
            kc_u, kc_m, kc_l = keltner(ltf, 20, 20, args.pro_kc_mult)
            ltf["KC_U"], ltf["KC_M"], ltf["KC_L"] = kc_u, kc_m, kc_l
            ltf["OBV"] = obv(ltf); ltf["CMF"] = cmf(ltf, args.pro_cmf_len)

            last_l = ltf.iloc[-1]

            vwap_val = vwap_daily(ltf)
            dist_vwap_pct = float("nan")
            if np.isfinite(vwap_val) and vwap_val != 0:
                dist_vwap_pct = abs((float(last_l["close"]) - vwap_val) / vwap_val) * 100.0

            close_h = htf["close"]
            htf["EMA9"] = ema(close_h, 9); htf["EMA20"] = ema(close_h, 20)
            last_h = htf.iloc[-1]

            bars_1h = approx_bars_for_1h(args.interval)
            if len(ltf) > bars_1h:
                ret_1h = float(ltf["close"].iloc[-1] / ltf["close"].iloc[-bars_1h] - 1.0)
            else:
                ret_1h = 0.0
            rs_data[sym] = ret_1h

            adx_pool.append(float(last_l["ADX"]))
            volpool.append(float(last_l["ATR14"] / max(float(last_l["close"]), 1e-9)))

            is_trend_up = bool(last_h["EMA9"] > last_h["EMA20"])
            is_breakout_hhv = bool(last_l["close"] > ltf["HHV"].iloc[-2])
            rsi_long_ok = bool(last_l["RSI"] >= args.min_rsi and rising(ltf["RSI"], 3))
            vr_ok = bool(last_l["vol_ratio"] >= args.min_vr)
            ema_stack_up = bool(last_l["EMA9"] > last_l["EMA20"] and last_l["close"] > last_l["EMA9"])
            dist = abs(float(last_l["close"]) - float(last_l["EMA9"]))
            atr_ok = bool(dist <= args.atr_mult * float(last_l["ATR14"]))

            is_trend_down = bool(last_h["EMA9"] < last_h["EMA20"])
            is_breakdown_llv = bool(last_l["close"] < ltf["LLV"].iloc[-2])
            rsi_short_ok = bool(last_l["RSI"] <= (100 - args.min_rsi) and not rising(ltf["RSI"], 3))
            ema_stack_down = bool(last_l["EMA9"] < last_l["EMA20"] and last_l["close"] < last_l["EMA9"])

            pro_long_ok = True; pro_short_ok = True
            if args.use_ema200_trend:
                pro_long_ok &= bool((last_l["close"] > last_l["EMA200"]) and (last_l["EMA50"] > last_l["EMA200"]))
                pro_short_ok &= bool((last_l["close"] < last_l["EMA200"]) and (last_l["EMA50"] < last_l["EMA200"]))
            if args.min_macd_hist is not None:
                pro_long_ok &= bool(last_l["MACD_HIST"] >= args.min_macd_hist)
                pro_short_ok &= bool(last_l["MACD_HIST"] <= -abs(args.min_macd_hist))
            if args.max_bbw > 0:
                pro_long_ok &= bool(last_l["BB_BW"] <= args.max_bbw)
                pro_short_ok &= bool(last_l["BB_BW"] <= args.max_bbw)
            if args.max_vwap_dist_pct > 0 and np.isfinite(dist_vwap_pct):
                pro_long_ok &= bool(dist_vwap_pct <= args.max_vwap_dist_pct)
                pro_short_ok &= bool(dist_vwap_pct <= args.max_vwap_dist_pct)

            if args.pro_mode:
                adx_ok_long = bool(last_l["ADX"] >= args.pro_adx_min and last_l["PLUS_DI"] > last_l["MINUS_DI"])
                adx_ok_short = bool(last_l["ADX"] >= args.pro_adx_min and last_l["MINUS_DI"] > last_l["PLUS_DI"])
                st_long = bool(last_l["ST_UP"]) and float(last_l["close"]) >= float(last_l["ST_LINE"])
                st_short = (not bool(last_l["ST_UP"])) and float(last_l["close"]) <= float(last_l["ST_LINE"])
                kc_long = float(last_l["close"]) > float(last_l["KC_U"])
                kc_short = float(last_l["close"]) < float(last_l["KC_L"])
                cmf_val = float(last_l["CMF"]) if np.isfinite(float(last_l["CMF"])) else 0.0
                cmf_long = cmf_val >= args.pro_cmf_min
                cmf_short = cmf_val <= -abs(args.pro_cmf_min)
                pro_long_ok &= adx_ok_long and st_long and kc_long and cmf_long
                pro_short_ok &= adx_ok_short and st_short and kc_short and cmf_short

            long_ok = is_trend_up and is_breakout_hhv and rsi_long_ok and vr_ok and ema_stack_up and atr_ok and pro_long_ok
            short_ok = is_trend_down and is_breakdown_llv and rsi_short_ok and vr_ok and ema_stack_down and atr_ok and pro_short_ok

            signal = "BUY" if (long_ok and not short_ok) else ("SELL" if (short_ok and not long_ok) else "WATCH")

            row = {
                "symbol": sym,
                "close": float(last_l["close"]),
                "EMA9": float(last_l["EMA9"]), "EMA20": float(last_l["EMA20"]),
                "EMA50": float(last_l["EMA50"]), "EMA200": float(last_l["EMA200"]),
                "RSI": float(last_l["RSI"]), "vol_ratio": float(last_l["vol_ratio"]),
                "ATR14": float(last_l["ATR14"]),
                "HHV": float(ltf["HHV"].iloc[-2]) if np.isfinite(ltf["HHV"].iloc[-2]) else float("nan"),
                "LLV": float(ltf["LLV"].iloc[-2]) if np.isfinite(ltf["LLV"].iloc[-2]) else float("nan"),
                "MACD_HIST": float(last_l["MACD_HIST"]),
                "BB_BW": float(last_l["BB_BW"]),
                "VWAP_D": float(vwap_val),
                "VWAP_DIST_PCT": float(dist_vwap_pct) if np.isfinite(dist_vwap_pct) else float("nan"),
                "PLUS_DI": float(last_l["PLUS_DI"]), "MINUS_DI": float(last_l["MINUS_DI"]), "ADX": float(last_l["ADX"]),
                "ST_LINE": float(last_l["ST_LINE"]), "ST_UP": bool(last_l["ST_UP"]),
                "KC_U": float(last_l["KC_U"]), "KC_L": float(last_l["KC_L"]),
                "OBV": float(last_l["OBV"]), "CMF": float(last_l["CMF"]) if np.isfinite(float(last_l["CMF"])) else float("nan"),
                "trend_up": bool(is_trend_up), "trend_down": bool(is_trend_down),
                "atr_ok": bool(atr_ok), "signal": signal,
                "RS_PCTL": float("nan"), "ANOMALY": False,
                "OBI": float("nan"), "TICK_Z": float("nan"),
                "RS_PCT": float(rs_percent_map.get(sym, float("nan"))),
            }
            rows.append(row)
            per_symbol_rows[sym] = row

        except Exception as e:
            print(f"[warn] compute {sym}: {e}", file=sys.stderr)
            continue

    if not rows:
        return pd.DataFrame()

    # RS percentile
    rs_vals = pd.Series(rs_data)
    rs_pctl = (rs_vals.rank(pct=True) * 100.0).to_dict()
    for sym, row in per_symbol_rows.items():
        row["RS_PCTL"] = float(rs_pctl.get(sym, np.nan))

    adx_med = float(np.nanmedian(adx_pool)) if adx_pool else 15.0
    vol_med = float(np.nanmedian(volpool)) if volpool else 0.01
    if adx_med >= 18 and vol_med >= 0.012:
        regime = "trend"; rs_boost, vwap_pen = 0.18, 0.10; min_rsi_adj = -1.0
    elif adx_med <= 14 and vol_med <= 0.008:
        regime = "mean";  rs_boost, vwap_pen = 0.10, 0.15; min_rsi_adj = +2.0
    else:
        regime = "chop";  rs_boost, vwap_pen = 0.12, 0.12; min_rsi_adj = +1.0

    out_rows: List[Dict[str, Any]] = []
    for row in rows:
        sym = row["symbol"]

        # Stable guard
        if args.exclude_stables:
            if STABLE_PAT.search(sym):
                continue
            if (row["BB_BW"] <= args.peg_bbw_max) and (row["ATR14"]/max(row["close"],1e-9) <= args.peg_atr_frac_max):
                continue

        # RS filter
        if np.isfinite(row["RS_PCTL"]) and (row["RS_PCTL"] < args.rs_min_pctl):
            if row["signal"] in ("BUY","SELL"):
                row["signal"] = "WATCH"

        # ---- WS enrich: OBI + Tick anomaly ----
        obi_bonus = 0.0
        tick_bonus = 0.0
        if ws_state is not None:
            obi_val = ws_state.obi.get(sym)
            if obi_val is not None:
                row["OBI"] = float(obi_val)
            zv = ws_state.tick_z_now.get(sym)
            if zv is not None:
                row["TICK_Z"] = float(zv)
                if ws_state.tick_flag.get(sym, False):
                    row["ANOMALY"] = True

            # OBI filter / bonus
            if args.use_obi_filter and np.isfinite(row["OBI"]):
                # yönle uyuşmazsa BUY/SELL'i WATCH'a düşür
                if row["signal"] == "BUY" and row["OBI"] < args.obi_min:
                    row["signal"] = "WATCH"
                if row["signal"] == "SELL" and row["OBI"] > -args.obi_min:
                    row["signal"] = "WATCH"

            # Bonuslar (yönle tutarlı)
            if row["signal"] in ("BUY","SELL") and np.isfinite(row["OBI"]):
                if row["signal"] == "BUY" and row["OBI"] >= args.obi_min:
                    obi_bonus = 6.0 + 0.2 * (row["OBI"] - args.obi_min)
                if row["signal"] == "SELL" and row["OBI"] <= -args.obi_min:
                    obi_bonus = 6.0 + 0.2 * (abs(row["OBI"]) - args.obi_min)
            if row["ANOMALY"]:
                tick_bonus = 8.0 + 0.5 * max(0.0, row.get("TICK_Z", 0.0) - args.tick_z)

        # Scoring
        score = 0.0
        if row["signal"] == "BUY":
            gap_bp = (row["EMA9"] - row["EMA20"]) / max(row["close"], 1e-9) * 10000
            rsi_excess = max(row["RSI"] - (args.min_rsi + min_rsi_adj), 0)
            volw = (row["vol_ratio"] - args.min_vr) * 12
            bonuses = (
                (10.0 if row["close"] > row["HHV"] else 0.0) +
                (6.0 if row["trend_up"] else 0.0) +
                (4.0 if row["atr_ok"] else 0.0) +
                (2.0 * max(row["MACD_HIST"], 0)) +
                (1.5 if row["ADX"] >= args.pro_adx_min else 0.0)
            )
            score = gap_bp + rsi_excess + volw + bonuses
        elif row["signal"] == "SELL":
            gap_bp = (row["EMA20"] - row["EMA9"]) / max(row["close"], 1e-9) * 10000
            rsi_excess = max((100 - (args.min_rsi + min_rsi_adj)) - row["RSI"], 0)
            volw = (row["vol_ratio"] - args.min_vr) * 12
            bonuses = (
                (10.0 if row["close"] < row["LLV"] else 0.0) +
                (6.0 if row["trend_down"] else 0.0) +
                (4.0 if row["atr_ok"] else 0.0) +
                (2.0 * max(-row["MACD_HIST"], 0)) +
                (1.5 if row["ADX"] >= args.pro_adx_min else 0.0)
            )
            score = gap_bp + rsi_excess + volw + bonuses

        # RS katkı + VWAP cezası + anomaly/obi bonusu
        if np.isfinite(row["RS_PCTL"]):
            score += (0.18 if regime=="trend" else 0.10 if regime=="mean" else 0.12) * (row["RS_PCTL"] - 50.0)
        if np.isfinite(row["VWAP_DIST_PCT"]):
            score -= (0.10 if regime=="trend" else 0.15 if regime=="mean" else 0.12) * row["VWAP_DIST_PCT"]
        score += obi_bonus + tick_bonus
        row["score"] = float(score)
        row["regime"] = regime
        out_rows.append(row)

    out = pd.DataFrame(out_rows)
    if out.empty:
        return out

    out = out.sort_values(["signal","score"], ascending=[False, False]).reset_index(drop=True)
    for c in ["close","EMA9","EMA20","EMA50","EMA200","ATR14","HHV","LLV","MACD_HIST","BB_BW","VWAP_D","VWAP_DIST_PCT",
              "PLUS_DI","MINUS_DI","ADX","ST_LINE","KC_U","KC_L","OBV","CMF","score","RS_PCTL","OBI","TICK_Z"]:
        out[c] = out[c].round(6)
    out["RSI"] = out["RSI"].round(2); out["vol_ratio"] = out["vol_ratio"].round(2)

    # Alerts
    for _, row in out.iterrows():
        sym = row["symbol"]; signal = row["signal"]
        if args.exclude_stables and (STABLE_PAT.search(sym) or (row["BB_BW"] <= args.peg_bbw_max and (row["ATR14"]/max(row["close"],1e-9) <= args.peg_atr_frac_max))):
            continue

        priority = (row["score"] >= args.priority_threshold) and signal in ("BUY","SELL")
        label = ("🔥 PRIORITY " if priority else "") + (("🚨 ALARM (LONG)" if signal=="BUY" else "⚠️ ALARM (SHORT)") if signal in ("BUY","SELL") else "👀 WATCH")

        if signal in ("BUY","SELL"):
            key = f"{sym}:{signal}"
            last_t = last_alert_time.get(key)
            if (last_t is None) or (now - last_t >= cooldown):
                    ts = now.strftime("%Y-%m-%d %H:%M:%S UTC")
                    # ATR-based SL/TP
                    atrv = row["ATR14"]
                    entry = row["close"]
                    direction = "LONG" if signal == "BUY" else "SHORT"
                    # EMA gap (bp)
                    ema_gap_bp = ((row["EMA9"] - row["EMA20"]) / max(row["close"], 1e-9) * 10000.0)

                    # Priority hesapla
                    pr = calc_priority_alert(
                        sym=sym,
                        side=direction,
                        adx=row["ADX"],
                        vwap_dist_pct=row["VWAP_DIST_PCT"],
                        atr=atrv,
                        rs_pct=row.get("RS_PCT", float("nan")),
                        ema_gap_bp=ema_gap_bp if direction == "LONG" else -ema_gap_bp,
                        macd_hist=row["MACD_HIST"],
                    )

                    # Priority 3 ise hiç göndermeyelim (gürültü)
                    if pr >= 3:
                        last_alert_time[key] = now  # spam engellemek için cooldown başlat
                        continue

                    pr_label = label_for_priority(pr)

                    if signal == "BUY":
                        sl = entry - 1.2 * atrv
                        tp1 = entry + 1.0 * atrv
                        tp2 = entry + 2.0 * atrv
                        label = f"{pr_label} — 🚨 ALARM (LONG)"
                        extras = (
                            f"HHV{args.hhv_n}: {row['HHV']:.6f} | ADX: {row['ADX']:.2f} | CMF: {row['CMF']:.3f} | RS%: {row.get('RS_PCT', float('nan')):.0f}\n"
                            f"ST_up: {row['ST_UP']} | KC: U={row['KC_U']:.6f} L={row['KC_L']:.6f} | VWAPΔ: {row['VWAP_DIST_PCT']:.2f}%\n"
                            f"SL≈{sl:.6f} | TP1≈{tp1:.6f} | TP2≈{tp2:.6f}"
                        )
                    else:
                        sl = entry + 1.2 * atrv
                        tp1 = entry - 1.0 * atrv
                        tp2 = entry - 2.0 * atrv
                        label = f"{pr_label} — ⚠️ ALARM (SHORT)"
                        extras = (
                            f"LLV{args.hhv_n}: {row['LLV']:.6f} | ADX: {row['ADX']:.2f} | CMF: {row['CMF']:.3f} | RS%: {row.get('RS_PCT', float('nan')):.0f}\n"
                            f"ST_up: {row['ST_UP']} | KC: U={row['KC_U']:.6f} L={row['KC_L']:.6f} | VWAPΔ: {row['VWAP_DIST_PCT']:.2f}%\n"
                            f"SL≈{sl:.6f} | TP1≈{tp1:.6f} | TP2≈{tp2:.6f}"
                        )

                    alert_msg = (
                        f"{label}: {sym}\n"
                        f"Fiyat: {row['close']:.6f}\n"
                        f"RSI: {row['RSI']:.2f} | VR: {row['vol_ratio']:.2f}\n"
                        f"EMA9: {row['EMA9']:.6f} | EMA20: {row['EMA20']:.6f} | EMA50: {row['EMA50']:.6f} | EMA200: {row['EMA200']:.6f}\n"
                        f"MACD_hist: {row['MACD_HIST']:.5f} | BB_BW: {row['BB_BW']:.4f}\n"
                        + extras
                    )
                    if args.beep:
                        beep()
                    print(f"[ALERT {ts}] {alert_msg.replace(chr(10),' | ')}")
                    if args.telegram:
                        send_telegram(alert_msg, bot_token=args.bot_token, chat_id=args.chat_id)
                    # CSV log (değişmeden kalabilir)
                    try:
                        import csv
                        fn = "alerts_log.csv"
                        write_header = not os.path.exists(fn)
                        with open(fn, "a", newline="") as f:
                            w = csv.writer(f)
                            if write_header:
                                w.writerow([
                                    "ts_utc","symbol","signal","close","RSI","vol_ratio","EMA9","EMA20","EMA50","EMA200","HHV","LLV","ATR14","MACD_HIST","BB_BW","VWAP_D","VWAP_DIST_PCT","PLUS_DI","MINUS_DI","ADX","ST_LINE","ST_UP","KC_U","KC_L","OBV","CMF","htf","trend_up","trend_down","RS_PCT","priority"
                                ])
                            w.writerow([
                                ts, sym, signal, row['close'], row['RSI'], row['vol_ratio'], row['EMA9'], row['EMA20'], row['EMA50'], row['EMA200'], row['HHV'], row['LLV'], row['ATR14'], row['MACD_HIST'], row['BB_BW'], row['VWAP_D'], row['VWAP_DIST_PCT'], row['PLUS_DI'], row['MINUS_DI'], row['ADX'], row['ST_LINE'], row['ST_UP'], row['KC_U'], row['KC_L'], row['OBV'], row['CMF'], args.htf_interval, row['trend_up'], row['trend_down'], row.get('RS_PCT', float('nan')), pr
                            ])
                    except Exception as e:  # noqa: BLE001
                        print(f"[log warn] {e}", file=sys.stderr)
                    last_alert_time[key] = now

        elif args.near_alerts and row["signal"] == "WATCH":
            try:
                    atrv = row["ATR14"]
                    cl = row["close"]
                    hhv_val = row["HHV"]
                    llv_val = row["LLV"]

                    adx_ok = row["ADX"] >= args.pro_adx_min

                    near_long = (abs(hhv_val - cl) <= args.near_hhv_mult * atrv) and row["trend_up"] and adx_ok
                    near_short = (abs(cl - llv_val) <= args.near_hhv_mult * atrv) and row["trend_down"] and adx_ok

                    if args.pro_mode:
                        adxv = row["ADX"]
                        adx_tol = max(0.0, args.pro_adx_min - 2.0)
                        near_long &= (row["trend_up"] and row["atr_ok"] and (adxv >= adx_tol))
                        near_short &= (row["trend_down"] and row["atr_ok"] and (adxv >= adx_tol))

                    if near_long or near_short:
                        near_key = f"{sym}:NEAR"
                        last_t = last_alert_time.get(near_key)
                        if (last_t is None) or (now - last_t >= timedelta(minutes=args.near_cooldown_mins)):
                            ts = now.strftime("%Y-%m-%d %H:%M:%S UTC")
                            direction = "LONG" if near_long else "SHORT"
                            gap_long = (abs(hhv_val - cl) / max(hhv_val, 1e-9) * 100.0) if near_long else float("nan")
                            gap_short = (abs(cl - llv_val) / max(llv_val, 1e-9) * 100.0) if near_short else float("nan")

                            # Priority hesapla (near)
                            pr = calc_priority_near(
                                sym=sym,
                                side=direction,
                                adx=row["ADX"],
                                vwap_dist_pct=row["VWAP_DIST_PCT"],
                                atr=atrv,
                                gap_hhv_pct=gap_long,
                                gap_llv_pct=gap_short,
                                rs_pct=row.get("RS_PCT", float("nan")),
                            )
                            if pr >= 3:
                                last_alert_time[near_key] = now
                                continue
                            pr_label = label_for_priority(pr)

                            near_msg = (
                                f"{pr_label}\n"
                                f"⏳ YAKIN KIRILIM ({direction}): {sym}\n"
                                f"Fiyat: {cl:.6f} | HHV{args.hhv_n}: {hhv_val:.6f} | LLV{args.hhv_n}: {llv_val:.6f}\n"
                                f"ATR14: {atrv:.6f} | Eşik: {args.near_hhv_mult}×ATR | "
                                f"ΔHHV%: {gap_long:.3f} | ΔLLV%: {gap_short:.3f}\n"
                                f"ADX: {row['ADX']:.2f} | ST_up: {row['ST_UP']} | VWAPΔ: {row['VWAP_DIST_PCT']:.2f}% | RS%: {row.get('RS_PCT', float('nan')):.0f}"
                            )
                            print(f"[NEAR {ts}] {near_msg.replace(chr(10),' | ')}")
                            if args.telegram:
                                send_telegram(near_msg, bot_token=args.bot_token, chat_id=args.chat_id)
                            last_alert_time[near_key] = now
            except Exception as e:
                print(f"[near warn] {sym}: {e}", file=sys.stderr)

    return out


def label_for_priority(p: int) -> str:
    return {1: "🔥 PRIORITY 1 — Strong", 2: "⚡ PRIORITY 2 — Watchlist", 3: "❌ PRIORITY 3 — Ignore"}.get(p, "⚪")

def calc_priority_near(
    *,
    sym: str,
    side: str,                  # "LONG" / "SHORT"
    adx: float,
    vwap_dist_pct: float,
    atr: float,
    gap_hhv_pct: float | float("nan"),
    gap_llv_pct: float | float("nan"),
    rs_pct: float | float("nan"),
) -> int:
    """Near-breakout sinyalleri için priority skorlaması.

    P1 (en iyi): ADX≥25, VWAPΔ≤3%, ATR>0, stable değil,
                 LONG: RS%≥75 ve ΔHHV%≤0.2   |  SHORT: RS%≤25 ve ΔLLV%≤0.2
    P2: ADX≥20, VWAPΔ≤4.5%, ATR>0, stable değil,
        LONG: RS%≥65 ve ΔHHV%≤0.5            |  SHORT: RS%≤35 ve ΔLLV%≤0.5
    Aksi: P3
    """
    if is_stable_symbol(sym) or atr <= 0 or math.isnan(vwap_dist_pct):
        return 3

    # Eşikler
    if side.upper() == "LONG":
        near_gap = gap_hhv_pct
        rs_good_p1 = (not math.isnan(rs_pct)) and (rs_pct >= 75)
        rs_good_p2 = (not math.isnan(rs_pct)) and (rs_pct >= 65)
        gap_ok_p1 = (not math.isnan(near_gap)) and (near_gap <= 0.2)
        gap_ok_p2 = (not math.isnan(near_gap)) and (near_gap <= 0.5)
    else:  # SHORT
        near_gap = gap_llv_pct
        rs_good_p1 = (not math.isnan(rs_pct)) and (rs_pct <= 25)
        rs_good_p2 = (not math.isnan(rs_pct)) and (rs_pct <= 35)
        gap_ok_p1 = (not math.isnan(near_gap)) and (near_gap <= 0.2)
        gap_ok_p2 = (not math.isnan(near_gap)) and (near_gap <= 0.5)

    # P1
    if (adx >= 25) and (vwap_dist_pct <= 3.0) and gap_ok_p1 and rs_good_p1:
        return 1

    # P2
    if (adx >= 20) and (vwap_dist_pct <= 4.5) and gap_ok_p2 and rs_good_p2:
        return 2

    return 3


STABLE_PREFIXES = ("USD", "FDUSD", "TUSD", "USDC", "USDT", "AEUR", "XUSD", "USD1", "EURI")
STABLE_EXACT = {"USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "AEURUSDT", "XUSDUSDT", "USD1USDT", "EURIUSDT"}

def is_stable_symbol(sym: str) -> bool:
    if sym in STABLE_EXACT:
        return True
    # örn: USDCUSDT gibi doğrudan peg çiftleri
    return sym.startswith(STABLE_PREFIXES)

def calc_priority_alert(
    *,
    sym: str,
    side: str,                # "LONG" / "SHORT"
    adx: float,
    vwap_dist_pct: float,
    atr: float,
    rs_pct: float | float("nan"),
    ema_gap_bp: float,        # EMA9-EMA20 farkı (bp) long için +, short için -
    macd_hist: float,
) -> int:
    """BUY/SELL (gerçek kırılım) alarmları için priority.
    P1: ADX≥25, VWAPΔ≤3%, ATR>0, stable değil, |EMA9-EMA20|≥6 bp, MACD_hist güçlü (|hist|≥0.02)
        + LONG: RS%≥75   | SHORT: RS%≤25
    P2: ADX≥20, VWAPΔ≤4.5%, ATR>0, |EMA9-EMA20|≥3 bp, |MACD_hist|≥0.01
        + LONG: RS%≥65   | SHORT: RS%≤35
    else P3
    """
    if is_stable_symbol(sym) or atr <= 0 or math.isnan(vwap_dist_pct):
        return 3

    ema_gap_abs = abs(ema_gap_bp)
    macd_abs = abs(macd_hist)

    if side.upper() == "LONG":
        rs_ok_p1 = (not math.isnan(rs_pct)) and (rs_pct >= 75)
        rs_ok_p2 = (not math.isnan(rs_pct)) and (rs_pct >= 65)
    else:
        rs_ok_p1 = (not math.isnan(rs_pct)) and (rs_pct <= 25)
        rs_ok_p2 = (not math.isnan(rs_pct)) and (rs_pct <= 35)

    # P1
    if (adx >= 25) and (vwap_dist_pct <= 3.0) and (ema_gap_abs >= 6.0) and (macd_abs >= 0.02) and rs_ok_p1:
        return 1
    # P2
    if (adx >= 20) and (vwap_dist_pct <= 4.5) and (ema_gap_abs >= 3.0) and (macd_abs >= 0.01) and rs_ok_p2:
        return 2
    return 3

# ----------------------------- CLI & main loop -----------------------------

def parse_args() -> "Args":
    ap = argparse.ArgumentParser()
    # Base
    ap.add_argument("--top", type=int, default=200)
    ap.add_argument("--interval", type=str, default="5m", help="Lower timeframe (LTF)")
    ap.add_argument("--htf-interval", type=str, default="15m", help="Higher timeframe (HTF) for trend alignment")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--min-vr", type=float, default=1.1)
    ap.add_argument("--min-rsi", type=float, default=52.0)
    ap.add_argument("--loop", type=int, default=30, help="Seconds between scans (0 = run once)")
    ap.add_argument("--cooldown-mins", type=int, default=10, help="Per-symbol minimum alert interval (minutes)")
    ap.add_argument("--beep", action="store_true", help="Terminal beep on alert")
    ap.add_argument("--telegram", action="store_true", help="Also send Telegram message")
    ap.add_argument("--bot-token", type=str, default=os.getenv("TELEGRAM_BOT_TOKEN", ""))
    ap.add_argument("--chat-id", type=str, default=os.getenv("TELEGRAM_CHAT_ID", ""))
    ap.add_argument("--hhv", dest="hhv_n", type=int, default=10, help="Lookback for HHV/LLV breakout window (bars)")
    ap.add_argument("--atr-mult", type=float, default=1.0, help="Max |close-EMA9| allowed as k * ATR14")
    ap.add_argument("--max-conns", type=int, default=60, help="Max concurrent HTTP connections")
    # Optional filters
    ap.add_argument("--use-ema200-trend", action="store_true", help="Require price>EMA200 & EMA50>EMA200 for longs; inverse for shorts")
    ap.add_argument("--min-macd-hist", type=float, default=None, help="Minimum MACD histogram for longs (<= -value for shorts). None=off")
    ap.add_argument("--max-bbw", type=float, default=0.0, help="Max Bollinger bandwidth (squeeze). 0=off")
    ap.add_argument("--max-vwap-dist-pct", type=float, default=0.0, help="Max distance to daily VWAP in percent. 0=off")
    ap.add_argument("--min-quote-vol", type=float, default=0.0, help="Filter universe by 24h quoteVolume >= this")
    # Pro Mode
    ap.add_argument("--pro-mode", action="store_true", help="Enable ADX, Supertrend, Keltner breakout, CMF filters with sensible defaults")
    ap.add_argument("--pro-adx-len", type=int, default=14)
    ap.add_argument("--pro-adx-min", type=float, default=20.0)
    ap.add_argument("--pro-st-len", type=int, default=10)
    ap.add_argument("--pro-st-mult", type=float, default=3.0)
    ap.add_argument("--pro-kc-mult", type=float, default=1.5)
    ap.add_argument("--pro-cmf-len", type=int, default=20)
    ap.add_argument("--pro-cmf-min", type=float, default=0.0)
    # Near-breakout
    ap.add_argument("--near-alerts", action="store_true", help="WATCH durumlarında HHV/LLV'ye ATR çarpanlı yakınlığı uyar.")
    ap.add_argument("--near-hhv-mult", type=float, default=0.5, help="Yakın sayılması için mesafe ≤ (mult × ATR14).")
    ap.add_argument("--near-cooldown-mins", type=int, default=5, help="Yakın uyarı cooldown (dk).")
    # Filters/scoring
    ap.add_argument("--exclude-stables", action="store_true", help="Stable/peg ve ultra-düşük volatil çiftleri dışla.")
    ap.add_argument("--rs-min-pctl", type=float, default=60.0, help="RS yüzdelik altı BUY/SELL WATCH’a düşer. (0-100)")
    ap.add_argument("--priority-threshold", type=float, default=25.0, help="SCORE ≥ eşik BUY/SELL 🔥 PRIORITY olur.")
    ap.add_argument("--universe-refresh-mins", type=int, default=5, help="Ticker/exchangeInfo yenileme aralığı (dk).")
    ap.add_argument("--peg-bbw-max", type=float, default=0.0045, help="Peg benzeri BBW üst sınırı (close oranı).")
    ap.add_argument("--peg-atr-frac-max", type=float, default=0.0045, help="Peg benzeri ATR/close üst sınırı.")
    # WS Lite
    ap.add_argument("--use-obi-filter", action="store_true", help="OBI yönü eşik altıysa BUY/SELL'i WATCH’a indir.")
    ap.add_argument("--obi-limit", type=int, default=20, help="OBI bonusu/filtre için hedeflenen min sembol derinliği (bilgi amaçlı).")
    ap.add_argument("--obi-min", type=float, default=5.0, help="OBI mutlak eşik (%) — yönle uyum aralığı.")
    ap.add_argument("--use-tick-anom", action="store_true", help="aggTrade tick-anomaly tespitini aç.")
    ap.add_argument("--tick-window", type=int, default=60, help="Anomali z-score penceresi (tick adedi).")
    ap.add_argument("--tick-z", type=float, default=3.0, help="Anomali z-score eşiği.")
    ap.add_argument("--tick-min-notional", type=float, default=15000.0, help="Tick anomaly için min notional (USD).")
    ap.add_argument("--ws-max", type=int, default=40, help="WS’e bağlanacak max sembol sayısı (likiditeye göre).")

    ns = ap.parse_args()
    return Args(
        top=ns.top, interval=ns.interval, htf_interval=ns.htf_interval, limit=ns.limit,
        min_vr=ns.min_vr, min_rsi=ns.min_rsi, loop=ns.loop, cooldown_mins=ns.cooldown_mins,
        beep=ns.beep, telegram=ns.telegram, bot_token=ns.bot_token, chat_id=ns.chat_id,
        hhv_n=ns.hhv_n, atr_mult=ns.atr_mult, max_conns=ns.max_conns,
        use_ema200_trend=ns.use_ema200_trend, min_macd_hist=ns.min_macd_hist, max_bbw=ns.max_bbw,
        max_vwap_dist_pct=ns.max_vwap_dist_pct, min_quote_vol=ns.min_quote_vol,
        pro_mode=ns.pro_mode, pro_adx_len=ns.pro_adx_len, pro_adx_min=ns.pro_adx_min,
        pro_st_len=ns.pro_st_len, pro_st_mult=ns.pro_st_mult, pro_kc_mult=ns.pro_kc_mult,
        pro_cmf_len=ns.pro_cmf_len, pro_cmf_min=ns.pro_cmf_min,
        near_alerts=ns.near_alerts, near_hhv_mult=ns.near_hhv_mult, near_cooldown_mins=ns.near_cooldown_mins,
        exclude_stables=ns.exclude_stables, rs_min_pctl=ns.rs_min_pctl,
        priority_threshold=ns.priority_threshold, universe_refresh_mins=ns.universe_refresh_mins,
        peg_bbw_max=ns.peg_bbw_max, peg_atr_frac_max=ns.peg_atr_frac_max,
        use_obi_filter=ns.use_obi_filter, obi_limit=ns.obi_limit, obi_min=ns.obi_min,
        use_tick_anom=ns.use_tick_anom, tick_window=ns.tick_window, tick_z=ns.tick_z,
        tick_min_notional=ns.tick_min_notional, ws_max=ns.ws_max
    )

async def async_main(args: Args):
    if args.telegram and (not args.bot_token or not args.chat_id):
        print("[warn] Telegram aktif ama --bot-token / --chat-id set edilmemiş. Telegram kapalı devam ediyorum.", file=sys.stderr)
        args.telegram = False

    last_alert_time: Dict[str, datetime] = {}
    conn = aiohttp.TCPConnector(limit=args.max_conns)
    timeout = aiohttp.ClientTimeout(total=60)

    ws_state = WSState() if (args.use_obi_filter or args.use_tick_anom) else None
    ws_task = None

    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        # ilk universe’ü al, buna göre WS stream aç
        syms_all, tickdf = await build_universe(args, session)
        tickdf = tickdf.sort_values("quoteVolume", ascending=False)
        ws_syms = tickdf["symbol"].tolist()[:args.ws_max]
        if ws_state is not None:
            ws_task = await start_ws_lite(ws_syms, ws_state, args.use_obi_filter, args.use_tick_anom, args.ws_max, args.tick_window, args.tick_z, args.tick_min_notional)

        while True:
            start = time.perf_counter()
            table = await scan_once(args, session=session, last_alert_time=last_alert_time, ws_state=ws_state)
            dur = time.perf_counter() - start
            if table is not None and not table.empty:
                print(table.head(30).to_string(index=False))
                regime = table["regime"].iat[0]
            else:
                print("No matches right now. Waiting for fresh momentum…")
                regime = "n/a"
            print(f"[loop] {dur:.2f}s, regime={regime}, symbols={args.top}")
            if args.loop <= 0:
                break
            await asyncio.sleep(args.loop)

    if ws_task:
        ws_task.cancel()
        try:
            await ws_task
        except Exception:
            pass

def main():
    try:
        args = parse_args()
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        print("Interrupted. Bye.")

if __name__ == "__main__":
    main()
