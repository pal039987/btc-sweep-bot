import os
import time
import threading
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask
from sklearn.ensemble import HistGradientBoostingClassifier

# ================= CONFIG =================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "9286595654:AAGQcpSJxwlesIilIVg0io9CDDY6F5eHiS8")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "1914902631")
GSHEET_WEBHOOK_URL = os.getenv("GSHEET_WEBHOOK_URL", "https://script.google.com/macros/s/AKfycbz4ILiLspICsqhSVN9SBuRkWoSOejKRqwbaLdfQ2W5cGDMj27ZI2rnKmOW7cCocO375/exec")

TARGETS = [
    ("SOLUSDT", "1h"),
    ("ETHUSDT", "2h"),
    ("ETHUSDT", "1h"),
    ("ETHUSDT", "4h"),
    ("SOLUSDT", "15m"),
    ("BTCUSDT", "1h"),
    ("XAUUSD", "15m"),   # Gold (Yahoo Finance: GC=F)
]

YFINANCE_MAP = {
    "XAUUSD": "GC=F",
}

RR_TARGET = 2.0
CRYPTO_THRESHOLD = 0.55   # BTC, ETH, SOL -> 55%+
GOLD_THRESHOLD = 0.60     # XAUUSD (Gold) -> 60%+
TRAIN_CANDLES = 3000
RETRAIN_HOURS = 24
SCAN_INTERVAL_SEC = 60

FEATURE_COLS = [
    "rsi", "atr_ratio", "body_ratio", "upper_wick", "lower_wick", "vol_ratio",
    "dist_ema50", "dist_ema200", "trend_htf", "hour", "dayofweek", "in_killzone", "sweep_depth"
]

app = Flask(__name__)
bot_status = {"state": "Starting...", "models_ready": 0, "open_trades": 0, "last_scan": "Never"}

# ================= TELEGRAM =================
def send_telegram(msg):
    if not TELEGRAM_TOKEN or "YOUR_BOT_TOKEN" in TELEGRAM_TOKEN:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=10)
    except Exception as e:
        print(f"Telegram Error: {e}")

# ================= GOOGLE SHEETS SYNC =================
def gsheet_post(payload):
    if not GSHEET_WEBHOOK_URL or "PASTE_YOUR" in GSHEET_WEBHOOK_URL:
        return
    try:
        requests.post(GSHEET_WEBHOOK_URL, json=payload, timeout=15)
    except Exception as e:
        print(f"GSheet Post Error: {e}")

def load_open_trades_from_sheet():
    if not GSHEET_WEBHOOK_URL or "PASTE_YOUR" in GSHEET_WEBHOOK_URL:
        return []
    try:
        r = requests.get(GSHEET_WEBHOOK_URL, timeout=15)
        if r.status_code == 200:
            trades = r.json()
            for t in trades:
                t["be_triggered"] = (abs(t["current_sl"] - t["entry"]) < 1e-6)
            print(f"📥 Loaded {len(trades)} open trades from Google Sheet")
            return trades
    except Exception as e:
        print(f"GSheet Load Error: {e}")
    return []

# ================= DATA FETCH =================
def fetch_yfinance_candles(ticker, interval, is_train=False):
    period = "60d" if is_train else "10d"
    try:
        df = yf.download(ticker, period=period, interval=interval, progress=False)
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        dt_col = "Datetime" if "Datetime" in df.columns else "Date"
        df = df.rename(columns={
            dt_col: "datetime", "Open": "open", "High": "high",
            "Low": "low", "Close": "close", "Volume": "volume"
        })
        df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(None)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        df["time"] = (df["datetime"].astype("int64") // 10**6)
        df = df[["time", "open", "high", "low", "close", "volume", "datetime"]].dropna()
        return df.drop_duplicates("time").reset_index(drop=True) if len(df) >= 250 else None
    except Exception as e:
        print(f"YFinance error {ticker} {interval}: {e}")
        return None

def fetch_candles(symbol, interval, total=300, is_train=False):
    if symbol in YFINANCE_MAP:
        return fetch_yfinance_candles(YFINANCE_MAP[symbol], interval, is_train=is_train)

    url = "https://data-api.binance.vision/api/v3/klines"
    all_data = []
    end_time = None
    while len(all_data) < total:
        limit = min(1000, total - len(all_data))
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        if end_time:
            params["endTime"] = end_time
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code != 200:
                break
            data = r.json()
            if not data:
                break
            all_data = data + all_data
            end_time = data[0][0] - 1
            if len(data) < limit:
                break
            time.sleep(0.1)
        except Exception as e:
            print(f"Fetch error {symbol} {interval}: {e}")
            break

    if len(all_data) < 250:
        return None

    df = pd.DataFrame(all_data, columns=[
        "time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["datetime"] = pd.to_datetime(df["time"], unit="ms")
    return df.drop_duplicates("time").reset_index(drop=True)

def get_live_price(symbol):
    try:
        if symbol in YFINANCE_MAP:
            df = yf.download(YFINANCE_MAP[symbol], period="1d", interval="1m", progress=False)
            if df.empty:
                return None
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            return float(df["Close"].iloc[-1])
        else:
            r = requests.get("https://data-api.binance.vision/api/v3/ticker/price", params={"symbol": symbol}, timeout=10)
            if r.status_code == 200:
                return float(r.json()["price"])
    except Exception as e:
        print(f"Live price error {symbol}: {e}")
    return None

# ================= FEATURES =================
def add_features(df):
    df = df.copy()
    df["ema20"] = df["close"].ewm(span=20).mean()
    df["ema50"] = df["close"].ewm(span=50).mean()
    df["ema200"] = df["close"].ewm(span=200).mean()

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["atr_ratio"] = df["atr"] / (df["atr"].rolling(50).mean() + 1e-9)

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    rng = (df["high"] - df["low"]).replace(0, 1e-9)
    df["body_ratio"] = (df["close"] - df["open"]).abs() / rng
    df["upper_wick"] = (df["high"] - df[["open", "close"]].max(axis=1)) / rng
    df["lower_wick"] = (df[["open", "close"]].min(axis=1) - df["low"]) / rng
    df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-9)
    df["dist_ema50"] = (df["close"] - df["ema50"]) / (df["atr"] + 1e-9)
    df["dist_ema200"] = (df["close"] - df["ema200"]) / (df["atr"] + 1e-9)
    df["trend_htf"] = np.where(df["ema50"] > df["ema200"], 1, -1)
    df["hour"] = df["datetime"].dt.hour
    df["dayofweek"] = df["datetime"].dt.day_of_week
    df["in_killzone"] = df["hour"].isin([7, 8, 9, 10, 13, 14, 15, 16]).astype(int)

    df["prev_high_20"] = df["high"].rolling(20).max().shift(1)
    df["prev_low_20"] = df["low"].rolling(20).min().shift(1)

    df["bull_sweep"] = (df["low"] < df["prev_low_20"]) & (df["close"] > df["prev_low_20"]) & (df["lower_wick"] > 0.4)
    df["bear_sweep"] = (df["high"] > df["prev_high_20"]) & (df["close"] < df["prev_high_20"]) & (df["upper_wick"] > 0.4)
    df["sweep_depth"] = np.where(
        df["bull_sweep"], (df["prev_low_20"] - df["low"]) / (df["atr"] + 1e-9),
        np.where(df["bear_sweep"], (df["high"] - df["prev_high_20"]) / (df["atr"] + 1e-9), 0.0)
    )
    return df.dropna().reset_index(drop=True)

# ================= MODEL TRAINING =================
def train_model(symbol, tf):
    df = fetch_candles(symbol, tf, TRAIN_CANDLES, is_train=True)
    if df is None:
        return None
    df = add_features(df)

    highs, lows, closes, atrs = df["high"].values, df["low"].values, df["close"].values, df["atr"].values
    bull, bear = df["bull_sweep"].values, df["bear_sweep"].values
    idx, outcomes, dirs = [], [], []

    for i in range(len(df) - 49):
        s = 1 if bull[i] else (-1 if bear[i] else 0)
        if s == 0:
            continue
        entry = closes[i]
        sl_dist = max(atrs[i] * 1.2, abs(entry - (lows[i] if s == 1 else highs[i])) + atrs[i] * 0.2)
        tp_dist = sl_dist * RR_TARGET
        hit = 0
        if s == 1:
            sl, tp = entry - sl_dist, entry + tp_dist
            for j in range(i + 1, i + 48):
                if lows[j] <= sl: hit = 0; break
                if highs[j] >= tp: hit = 1; break
        else:
            sl, tp = entry + sl_dist, entry - tp_dist
            for j in range(i + 1, i + 48):
                if highs[j] >= sl: hit = 0; break
                if lows[j] <= tp: hit = 1; break
        idx.append(i); outcomes.append(hit); dirs.append(s)

    if len(idx) < 30:
        return None

    X = df.loc[idx, FEATURE_COLS].copy()
    X["direction"] = dirs
    y = np.array(outcomes)

    model = HistGradientBoostingClassifier(
        max_iter=150, max_depth=4, learning_rate=0.05,
        min_samples_leaf=15, l2_regularization=0.5, random_state=42
    )
    model.fit(X, y)
    print(f"✅ Trained {symbol} [{tf}] on {len(X)} sweeps")
    return model

# ================= OPEN TRADE TRACKER (TP / SL / 1:1 TRAILING SL) =================
def check_open_trades(open_trades):
    still_open = []
    for t in open_trades:
        price = get_live_price(t["pair"])
        if price is None:
            still_open.append(t)
            continue

        is_buy = (t["side"] == "BUY")
        risk = abs(t["entry"] - t["initial_sl"])
        be_trigger_price = (t["entry"] + risk) if is_buy else (t["entry"] - risk)
        decimals = 2 if t["pair"] == "XAUUSD" else 4
        now_str = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

        # 1. Check 1:1 Trailing SL (Move SL to Breakeven)
        if not t["be_triggered"]:
            if (is_buy and price >= be_trigger_price) or (not is_buy and price <= be_trigger_price):
                t["be_triggered"] = True
                t["current_sl"] = t["entry"]
                gsheet_post({
                    "action": "update",
                    "trade_id": t["trade_id"],
                    "current_sl": round(t["current_sl"], decimals),
                    "status": "OPEN",
                    "result_r": 0
                })
                send_telegram(
                    f"🛡️ <b>TRAILING SL ACTIVATED (1:1 Hit)</b>\n"
                    f"🪙 <b>Pair:</b> {t['pair']} ({t['tf']})\n"
                    f"🔒 <b>SL Moved to Breakeven:</b> {t['entry']:.{decimals}f}"
                )

        # 2. Check TP Hit
        if (is_buy and price >= t["tp"]) or (not is_buy and price <= t["tp"]):
            gsheet_post({
                "action": "update",
                "trade_id": t["trade_id"],
                "current_sl": round(t["current_sl"], decimals),
                "status": "WIN",
                "result_r": RR_TARGET,
                "closed_at": now_str
            })
            send_telegram(
                f"✅ <b>TP HIT (+{RR_TARGET}R)</b>\n"
                f"🪙 <b>Pair:</b> {t['pair']} ({t['tf']}) | {t['side']}\n"
                f"🎯 <b>Closed at:</b> {price:.{decimals}f}"
            )
            continue

        # 3. Check SL / Breakeven Hit
        if (is_buy and price <= t["current_sl"]) or (not is_buy and price >= t["current_sl"]):
            status = "BREAKEVEN" if t["be_triggered"] else "LOSS"
            res_r = 0.0 if t["be_triggered"] else -1.0
            emoji = "🟡" if t["be_triggered"] else "🛑"
            gsheet_post({
                "action": "update",
                "trade_id": t["trade_id"],
                "current_sl": round(t["current_sl"], decimals),
                "status": status,
                "result_r": res_r,
                "closed_at": now_str
            })
            send_telegram(
                f"{emoji} <b>{status} HIT ({res_r:+.1f}R)</b>\n"
                f"🪙 <b>Pair:</b> {t['pair']} ({t['tf']}) | {t['side']}\n"
                f"📍 <b>Closed at:</b> {price:.{decimals}f}"
            )
            continue

        still_open.append(t)

    return still_open

# ================= BACKGROUND BOT LOOP =================
def bot_loop():
    models = {}
    last_candle_time = {}
    last_train_time = 0
    open_trades = load_open_trades_from_sheet()

    while True:
        try:
            # 1. Train / Retrain every 24h
            if time.time() - last_train_time > RETRAIN_HOURS * 3600 or not models:
                bot_status["state"] = "Training models..."
                for sym, tf in TARGETS:
                    m = train_model(sym, tf)
                    if m is not None:
                        models[(sym, tf)] = m
                last_train_time = time.time()
                bot_status["models_ready"] = len(models)
                bot_status["state"] = "Running"

                pairs_text = "\n".join([f"• {s} ({t})" for s, t in models.keys()])
                send_telegram(
                    f"🚀 <b>Multi-Asset Sweep Bot Live!</b>\n"
                    f"Crypto: {int(CRYPTO_THRESHOLD*100)}% | Gold: {int(GOLD_THRESHOLD*100)}% | RR: 1:{RR_TARGET}\n"
                    f"📊 Google Sheet Logger + 1:1 Trailing SL Active\n\n"
                    f"<b>Active Setups:</b>\n{pairs_text}"
                )

            # 2. Track Open Trades (TP / SL / Trailing SL)
            if open_trades:
                open_trades = check_open_trades(open_trades)
                bot_status["open_trades"] = len(open_trades)

            # 3. Scan for New Signals
            for (sym, tf), model in models.items():
                df = fetch_candles(sym, tf, total=300, is_train=False)
                if df is None:
                    continue
                df = add_features(df)
                if len(df) < 5:
                    continue

                row = df.iloc[-2]
                c_time = int(row["time"])

                if last_candle_time.get((sym, tf)) == c_time:
                    continue
                last_candle_time[(sym, tf)] = c_time

                s = 1 if row["bull_sweep"] else (-1 if row["bear_sweep"] else 0)
                if s == 0:
                    continue

                X_live = pd.DataFrame([row[FEATURE_COLS].to_dict()])
                X_live["direction"] = s
                prob = float(model.predict_proba(X_live)[0, 1])

                req_threshold = GOLD_THRESHOLD if sym == "XAUUSD" else CRYPTO_THRESHOLD

                if prob >= req_threshold:
                    entry = float(row["close"])
                    atr = float(row["atr"])
                    sl_dist = max(atr * 1.2, abs(entry - (row["low"] if s == 1 else row["high"])) + atr * 0.2)
                    tp_dist = sl_dist * RR_TARGET

                    if s == 1:
                        side_str = "BUY"
                        side_label = "🟢 BUY (Bullish Sweep)"
                        sl, tp = entry - sl_dist, entry + tp_dist
                    else:
                        side_str = "SELL"
                        side_label = "🔴 SELL (Bearish Sweep)"
                        sl, tp = entry + sl_dist, entry - tp_dist

                    decimals = 2 if sym == "XAUUSD" else 4
                    trade_id = f"{sym}_{tf}_{int(time.time())}"
                    now_str = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

                    # Log to Google Sheet & Track in Memory
                    gsheet_post({
                        "action": "open",
                        "trade_id": trade_id,
                        "date": now_str,
                        "pair": sym,
                        "tf": tf,
                        "side": side_str,
                        "conf": round(prob * 100, 1),
                        "entry": round(entry, decimals),
                        "sl": round(sl, decimals),
                        "tp": round(tp, decimals)
                    })

                    open_trades.append({
                        "trade_id": trade_id,
                        "pair": sym,
                        "tf": tf,
                        "side": side_str,
                        "entry": entry,
                        "initial_sl": sl,
                        "current_sl": sl,
                        "tp": tp,
                        "be_triggered": False
                    })
                    bot_status["open_trades"] = len(open_trades)

                    msg = (
                        f"⚡ <b>ICT LIQUIDITY SWEEP SIGNAL</b>\n\n"
                        f"🪙 <b>Pair:</b> {sym} ({tf})\n"
                        f"📊 <b>Type:</b> {side_label}\n"
                        f"🤖 <b>AI Confidence:</b> {prob*100:.1f}%\n\n"
                        f"🎯 <b>Entry:</b> {entry:.{decimals}f}\n"
                        f"🛑 <b>Stop Loss:</b> {sl:.{decimals}f}\n"
                        f"✅ <b>Take Profit (1:2):</b> {tp:.{decimals}f}\n"
                        f"🛡️ <b>Trailing SL:</b> Moves to BE at 1:1"
                    )
                    send_telegram(msg)
                    print(f"🚨 Alert & Sheet logged: {sym} {tf} | Conf: {prob*100:.1f}%")

            bot_status["last_scan"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        except Exception as e:
            print(f"Loop Error: {e}")

        time.sleep(SCAN_INTERVAL_SEC)

# ================= WEB SERVER =================
@app.route("/")
def home():
    return (
        f"Multi-Asset Sweep Bot is {bot_status['state']} | "
        f"Models: {bot_status['models_ready']} | "
        f"Open Trades: {bot_status['open_trades']} | "
        f"Last Scan: {bot_status['last_scan']}"
    ), 200

if __name__ == "__main__":
    t = threading.Thread(target=bot_loop, daemon=True)
    t.start()
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
