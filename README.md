# SwingTradeBot
2day-2week swing trade

pandas
yfinance
ccxt
requests
AAPL
AMD
TSLA
PLTR
SOFI
HOOD
IONQ
ACHR
JOBY
ASTS
RCAT
ONDS
SMCI
COIN
MARA
RIOT
market,symbol,entry_date,entry_price
stock,PLTR,2026-12-11,25.00
crypto,BTC/USD,2026-12-11,90000
{
  "buy_alerts": [],
  "holding_alerts": []
}

import os
import json
import csv
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests
import pandas as pd
import yfinance as yf
import ccxt

ET = ZoneInfo("America/New_York")

# -------- SETTINGS --------
MIN_STOCK_DOLLAR_VOLUME = 1_000_000
MIN_CRYPTO_DOLLAR_VOLUME = 5_000_000
MIN_RELATIVE_VOLUME = 1.20
MIN_ATR_PCT = 0.01
MAX_ATR_PCT = 0.08
MAX_STOP_PCT = 0.05
ATR_STOP_MULTIPLE = 1.5
MIN_REWARD_RISK = 2.0
MAX_HOLD_DAYS = 14
CRYPTO_SCAN_LIMIT = 15

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

# -------- TELEGRAM --------
def alert(message):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    response = requests.post(
        url,
        json={"chat_id": CHAT_ID, "text": message},
        timeout=20
    )
    response.raise_for_status()

# -------- FILES / STATE --------
def load_state():
    try:
        with open("state.json", "r") as f:
            return json.load(f)
    except Exception:
        return {"buy_alerts": [], "holding_alerts": []}

def save_state(state):
    with open("state.json", "w") as f:
        json.dump(state, f, indent=2)

def stock_symbols():
    with open("stocks.txt", "r") as f:
        return [
            line.strip().upper()
            for line in f
            if line.strip() and not line.strip().startswith("#")
        ]

def holdings():
    try:
        with open("holdings.csv", newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []

# -------- INDICATORS --------
def indicators(df):
    if df is None or len(df) < 30:
        return None

    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    required = {"high", "low", "close", "volume"}
    if not required.issubset(df.columns):
        return None

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs()
    ], axis=1).max(axis=1)

    atr = true_range.rolling(14).mean().iloc[-1]

    change = close.diff()
    gain = change.clip(lower=0).rolling(14).mean().iloc[-1]
    loss = (-change.clip(upper=0)).rolling(14).mean().iloc[-1]

    if pd.isna(gain) or pd.isna(loss):
        return None
    if loss == 0:
        rsi = 100.0
    else:
        rsi = 100 - (100 / (1 + gain / loss))

    if len(close) < 21:
        return None

    last_close = float(close.iloc[-1])
    if last_close <= 0 or pd.isna(atr):
        return None

    return {
        "close": last_close,
        "return_5d": last_close / float(close.iloc[-6]) - 1,
        "return_20d": last_close / float(close.iloc[-21]) - 1,
        "rsi": float(rsi),
        "atr": float(atr),
        "atr_pct": float(atr / last_close),
        "relative_volume": (
            float(volume.iloc[-1] / volume.iloc[-21:-1].mean())
            if volume.iloc[-21:-1].mean() > 0 else 0
        ),
        "avg_dollar_volume": float(
            (close.iloc[-21:-1] * volume.iloc[-21:-1]).mean()
        )
    }

def stock_data(symbol):
    daily = yf.Ticker(symbol).history(
        period="3mo", interval="1d", auto_adjust=True
    )
    if daily.empty:
        return None

    # Avoid using today's unfinished daily candle.
    today_et = datetime.now(ET).date()
    daily = daily[daily.index.date < today_et]
    stats = indicators(daily)
    if not stats:
        return None

    intraday = yf.Ticker(symbol).history(
        period="1d", interval="15m", prepost=True, auto_adjust=True
    )
    if intraday.empty:
        price = stats["close"]
    else:
        price = float(intraday["Close"].dropna().iloc[-1])

    stats["price"] = price
    stats["dollar_volume"] = stats["avg_dollar_volume"]
    return stats

# -------- CRYPTO DATA --------
def crypto_exchange():
    return ccxt.binanceus({
        "enableRateLimit": True,
        "timeout": 20000
    })

def crypto_symbols(exchange):
    tickers = exchange.fetch_tickers()
    candidates = []

    for symbol, ticker in tickers.items():
        if not symbol.endswith("/USD"):
            continue
        if any(x in symbol for x in ["UP/", "DOWN/", "BULL/", "BEAR/"]):
            continue

        quote_volume = ticker.get("quoteVolume") or 0
        if quote_volume >= MIN_CRYPTO_DOLLAR_VOLUME:
            candidates.append((symbol, quote_volume))

    candidates.sort(key=lambda x: x[1], reverse=True)
    return [x[0] for x in candidates[:CRYPTO_SCAN_LIMIT]]

def crypto_data(exchange, symbol):
    candles = exchange.fetch_ohlcv(
        symbol, timeframe="1d", limit=60
    )
    if not candles or len(candles) < 31:
        return None

    df = pd.DataFrame(
        candles,
        columns=["time", "open", "high", "low", "close", "volume"]
    )

    # Remove the current, unfinished UTC daily candle.
    today_utc = datetime.now(timezone.utc).date()
    df["date"] = pd.to_datetime(df["time"], unit="ms", utc=True).dt.date
    df = df[df["date"] < today_utc]

    stats = indicators(df)
    if not stats:
        return None

    ticker = exchange.fetch_ticker(symbol)
    price = ticker.get("last")
    if not price:
        return None

    stats["price"] = float(price)
    stats["dollar_volume"] = stats["avg_dollar_volume"]
    return stats

# -------- SIGNAL CALCULATIONS --------
def trade_levels(price, atr):
    stop_distance = min(ATR_STOP_MULTIPLE * atr, MAX_STOP_PCT * price)
    stop = price - stop_distance
    risk_pct = stop_distance / price

    targets = {
        "10%": price * 1.10,
        "15%": price * 1.15,
        "25%": price * 1.25
    }

    reward_risk = (targets["10%"] - price) / stop_distance
    return stop, targets, risk_pct, reward_risk

def qualifies(stats, market):
    if not stats:
        return False

    min_dollar_volume = (
        MIN_STOCK_DOLLAR_VOLUME if market == "stock"
        else MIN_CRYPTO_DOLLAR_VOLUME
    )

    return all([
        stats["price"] > 0,
        stats["dollar_volume"] >= min_dollar_volume,
        stats["return_5d"] >= 0.02,
        stats["return_20d"] > 0,
        50 <= stats["rsi"] <= 75,
        stats["relative_volume"] >= MIN_RELATIVE_VOLUME,
        MIN_ATR_PCT <= stats["atr_pct"] <= MAX_ATR_PCT
    ])

def scan_candidate(market, symbol, stats, state):
    if not qualifies(stats, market):
        return

    price = stats["price"]
    stop, targets, risk_pct, rr = trade_levels(price, stats["atr"])

    if rr < MIN_REWARD_RISK:
        return

    today = datetime.now(ET).date().isoformat()
    key = f"{market}:{symbol}:{today}"
    if key in state["buy_alerts"]:
        return

    message = (
        f"BUY CANDIDATE — {market.upper()}\n"
        f"Symbol: {symbol}\n"
        f"Reference entry: {price:.8g}\n"
        f"ATR stop: {stop:.8g} ({risk_pct:.1%} risk)\n"
        f"Target 1 (+10%): {targets['10%']:.8g}\n"
        f"Target 2 (+15%): {targets['15%']:.8g}\n"
        f"Target 3 (+25%): {targets['25%']:.8g}\n"
        f"Reward/risk to +10%: {rr:.2f}:1\n"
        f"5-day return: {stats['return_5d']:.1%}\n"
        f"20-day return: {stats['return_20d']:.1%}\n"
        f"RSI(14): {stats['rsi']:.1f}\n"
        f"Relative volume: {stats['relative_volume']:.2f}x\n"
        f"ATR: {stats['atr']:.8g} ({stats['atr_pct']:.1%})\n"
        f"Maximum planned holding period: {MAX_HOLD_DAYS} days\n"
        "Signal only — confirm data and liquidity before trading."
    )
    alert(message)
    state["buy_alerts"].append(key)

# -------- OPEN POSITION MONITOR --------
def monitor_holding(row, state, get_data):
    market = row["market"].strip().lower()
    symbol = row["symbol"].strip().upper()

    try:
        entry = float(row["entry_price"])
        entry_date = datetime.strptime(
            row["entry_date"].strip(), "%Y-%m-%d"
        ).date()
    except Exception:
        print(f"Bad holdings row: {row}")
        return

    if entry <= 0:
        return

    stats = get_data(symbol)
    if not stats:
        return

    price = stats["price"]
    stop, targets, _, _ = trade_levels(entry, stats["atr"])
    age = (datetime.now(ET).date() - entry_date).days
    position_key = f"{market}:{symbol}:{entry_date.isoformat()}"

    checks = [
        ("STOP", price <= stop,
         f"Price {price:.8g} reached/broke stop {stop:.8g}."),
        ("T1", price >= targets["10%"],
         f"Price reached +10% target: {targets['10%']:.8g}."),
        ("T2", price >= targets["15%"],
         f"Price reached +15% target: {targets['15%']:.8g}."),
        ("T3", price >= targets["25%"],
         f"Price reached +25% target: {targets['25%']:.8g}."),
        ("TIME", age >= MAX_HOLD_DAYS,
         f"Position is {age} days old. Review time-based exit.")
    ]

    for label, triggered, detail in checks:
        key = f"{position_key}:{label}"
        if triggered and key not in state["holding_alerts"]:
            alert(
                f"POSITION EXIT / REVIEW — {market.upper()} {symbol}\n"
                f"Entry: {entry:.8g} | Latest: {price:.8g}\n"
                f"{detail}\n"
                "This is an alert, not an automatic order."
            )
            state["holding_alerts"].append(key)

# -------- MAIN LOOP --------
def main():
    state = load_state()
    now = datetime.now(ET)
    is_weekday = now.weekday() < 5
    market_open = (
        is_weekday and
        (now.hour > 9 or (now.hour == 9 and now.minute >= 30)) and
        (now.hour < 16)
    )

    # Stock data is checked during regular U.S. market hours.
    if market_open:
        for symbol in stock_symbols():
            try:
                stats = stock_data(symbol)
                scan_candidate("stock", symbol, stats, state)
            except Exception as e:
                print(f"Stock error {symbol}: {e}")
                time.sleep(1)

    # Crypto scans continue around the clock.
    exchange = crypto_exchange()
    try:
        for symbol in crypto_symbols(exchange):
            try:
                stats = crypto_data(exchange, symbol)
                scan_candidate("crypto", symbol, stats, state)
            except Exception as e:
                print(f"Crypto error {symbol}: {e}")
                time.sleep(1)

        def get_crypto(symbol):
            return crypto_data(exchange, symbol)

        def get_stock(symbol):
            return stock_data(symbol)

        for row in holdings():
            try:
                market = row["market"].strip().lower()
                if market == "crypto":
                    monitor_holding(row, state, get_crypto)
                elif market == "stock":
                    monitor_holding(row, state, get_stock)
            except Exception as e:
                print(f"Holding error: {e}")
    finally:
        save_state(state)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"BOT FAILED: {e}")
        alert(f"Swing bot error: {e}")
        raise
name: Swing Signal Bot

on:
  schedule:
    - cron: "*/15 * * * *"
  workflow_dispatch:

permissions:
  contents: write

concurrency:
  group: swing-signal-bot
  cancel-in-progress: false

jobs:
  scan:
    runs-on: ubuntu-latest
    steps:
      - name: Get bot files
        uses: actions/checkout@v4

      - name: Install Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Run scanner
        env:
          TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
          TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}
        run: python bot.py

      - name: Save alert history
        run: |
          git config user.name "Swing Signal Bot"
          git config user.email "actions@users.noreply.github.com"
          git add state.json
          git diff --cached --quiet || git commit -m "Update bot alert history"
          git push