import os
import time
import threading
import xml.etree.ElementTree as ET
import requests
import numpy as np
import pandas as pd
import joblib
from flask import Flask

# --- Config (Render Environment Variables se aayega) ---
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")  # Optional: Live News Sentiment ke liye
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.35"))

# --- Load Saved AI Model ---
bundle = joblib.load("btc_5m_active_sweep_model.pkl")
MODEL = bundle["model"]
FEATURES = bundle["features"]
MIN_SL_PCT = bundle.get("min_sl_pct", 0.0025)

app = Flask(__name__)

@app.route("/")
def home():
    return "BTC 5m Liquidity Sweep Bot is Running 24/7!", 200


def send_telegram(msg: str):
    if not TELEGRAM_TOKEN or not CHAT_ID:
        print("[WARN] Telegram Token/Chat ID missing:\n", msg)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=10)
    except Exception as e:
        print("Telegram Error:", e)


def get_news_sentiment(direction_str: str) -> str:
    """Signal aane par hi CoinDesk RSS + Gemini se live BTC news check karega."""
    if not GEMINI_API_KEY:
        return "News Filter: Off (Add GEMINI_API_KEY to enable)"
    try:
        rss = requests.get("https://www.coindesk.com/arc/outboundfeeds/rss/", timeout=8)
        root = ET.fromstring(rss.content)
        headlines = [item.find("title").text for item in root.findall(".//item")[:5] if item.find("title") is not None]
        if not headlines:
            return "News: No recent headlines"

        prompt = (
            f"A BTC/USDT 5m {direction_str} Liquidity Sweep setup just triggered. "
            f"Read these latest crypto headlines and reply in 2 short lines:\n"
            f"Line 1: Sentiment (Bullish / Bearish / Neutral) + Spike Risk (Low / High)\n"
            f"Line 2: 1-sentence summary of the biggest BTC impact.\n\n"
            + "\n".join(f"- {h}" for h in headlines)
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
        res = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=12).json()
        return res["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        return f"News Check Skipped ({e})"


def fetch_btc_5m(limit=400) -> pd.DataFrame:
    # data-api.binance.vision Render US/EU servers par geo-block nahi hota
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": "BTCUSDT", "interval": "5m", "limit": limit}
    data = requests.get(url, params=params, timeout=10).json()
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
            "quote_vol", "trades", "taker_buy_vol", "taker_buy_quote", "ignore"]
    df = pd.DataFrame(data, columns=cols)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
    for c in ["open", "high", "low", "close", "volume", "taker_buy_vol"]:
        df[c] = df[c].astype(float)
    return df


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema15"] = df["close"].ewm(span=15, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema9_slope"] = df["ema9"].pct_change(3) * 100
    df["ema_gap"] = (df["ema9"] - df["ema15"]) / df["close"] * 100

    prev_c = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_c).abs(),
        (df["low"] - prev_c).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()

    delta = df["close"].diff()
    ag = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    al = (-delta).clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + (ag / (al + 1e-9))))

    df["vol_spike"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-9)
    df["taker_buy_ratio"] = df["taker_buy_vol"] / (df["volume"] + 1e-9)

    cr = (df["high"] - df["low"]) + 1e-9
    df["body_ratio"] = (df["close"] - df["open"]).abs() / cr
    df["lower_wick_ratio"] = (df[["open", "close"]].min(axis=1) - df["low"]) / cr
    df["upper_wick_ratio"] = (df["high"] - df[["open", "close"]].max(axis=1)) / cr

    df["trend_1h"] = (df["close"] > df["close"].ewm(span=240, adjust=False).mean()).astype(int)
    df["trend_4h"] = (df["close"] > df["close"].ewm(span=960, adjust=False).mean()).astype(int)
    df["dist_ema50"] = (df["close"] - df["ema50"]) / (df["atr"] + 1e-9)
    df["hour"] = df["timestamp"].dt.hour

    prev_low = df["low"].shift(1).rolling(20).min()
    prev_high = df["high"].shift(1).rolling(20).max()

    df["setup_long"] = (
        (df["low"] < prev_low) & (df["close"] > prev_low) &
        (df["lower_wick_ratio"] > 0.40) & (df["vol_spike"] > 1.2)
    ).astype(int)

    df["setup_short"] = (
        (df["high"] > prev_high) & (df["close"] < prev_high) &
        (df["upper_wick_ratio"] > 0.40) & (df["vol_spike"] > 1.2)
    ).astype(int)

    df["direction"] = np.where(df["setup_long"] == 1, 1, np.where(df["setup_short"] == 1, -1, 0))
    df["sweep_depth_atr"] = np.where(
        df["setup_long"] == 1, (prev_low - df["low"]) / (df["atr"] + 1e-9),
        np.where(df["setup_short"] == 1, (df["high"] - prev_high) / (df["atr"] + 1e-9), 0.0)
    )
    df["wick_strength"] = np.where(df["setup_long"] == 1, df["lower_wick_ratio"], df["upper_wick_ratio"])
    df["rsi_extreme"] = np.where(df["setup_long"] == 1, 100 - df["rsi"], df["rsi"])
    df["risk_pct"] = (1.2 * df["atr"]) / df["close"]
    return df


def scanner_loop():
    last_ts = None
    send_telegram("<b>BTC 5m Liquidity Sweep Bot Started!</b>\nActive Market Filter: SL >= 0.25%")

    while True:
        try:
            df = fetch_btc_5m(limit=400)
            df = compute_features(df)

            # iloc[-2] = sabse latest CLOSED 5m candle (iloc[-1] abhi chal rahi hoti hai)
            row = df.iloc[-2]
            candle_ts = row["timestamp"]

            if candle_ts != last_ts:
                last_ts = candle_ts
                is_setup = (row["setup_long"] == 1) or (row["setup_short"] == 1)

                if is_setup and row["risk_pct"] >= MIN_SL_PCT:
                    X = pd.DataFrame([row[FEATURES]])
                    prob = float(MODEL.predict_proba(X)[0][1])

                    if prob >= CONF_THRESHOLD:
                        side = "LONG (Buy)" if row["setup_long"] == 1 else "SHORT (Sell)"
                        tier = "A+ SNIPER" if prob >= 0.45 else "ACTIVE SETUP"
                        news_info = get_news_sentiment(side)

                        msg = (
                            f"<b>BTC/USDT 5m — {side}</b>\n"
                            f"<b>Tier:</b> {tier}\n"
                            f"<b>AI Confidence:</b> {prob*100:.1f}%\n"
                            f"<b>Close Price:</b> ${row['close']:,.2f}\n"
                            f"<b>Volatility (Ref SL):</b> {row['risk_pct']*100:.2f}%\n"
                            f"<b>Candle (UTC):</b> {candle_ts}\n\n"
                            f"<b>Live News Check:</b>\n{news_info}"
                        )
                        send_telegram(msg)
                        print(f"[ALERT SENT] {candle_ts} | {side} | Conf: {prob*100:.1f}%")
                    else:
                        print(f"[SKIP] {candle_ts} | Setup found but low conf: {prob*100:.1f}%")
                else:
                    print(f"[SCAN] {candle_ts} | No active setup | SL%: {row['risk_pct']*100:.2f}%")
        except Exception as e:
            print("Scanner Error:", e)

        time.sleep(20)


if __name__ == "__main__":
    t = threading.Thread(target=scanner_loop, daemon=True)
    t.start()
    port = int(os.getenv("PORT", "10000"))
    app.run(host="0.0.0.0", port=port)
