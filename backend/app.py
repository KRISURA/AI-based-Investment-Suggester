from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import yfinance as yf

app = Flask(__name__)
CORS(app)

# ---- Load trained ML model ----
model = joblib.load("market_model.pkl")


@app.route("/")
def home():
    return "AI Investment Backend Running!"


# ============================================================
# 🔮 Prediction API (User Recommendation)
# ============================================================
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    investment_type = data.get("investment_type")
    amount = data.get("amount")
    age = data.get("age")
    risk = data.get("risk")
    horizon = data.get("horizon")

    # ---- Fetch LIVE NIFTY Data ----
    market = yf.download("^NSEI", period="6mo", interval="1d")

    market["Daily_Return"] = market["Close"].pct_change()
    market["MA20"] = market["Close"].rolling(20).mean()
    market["MA50"] = market["Close"].rolling(50).mean()
    market["Volatility"] = market["Daily_Return"].rolling(20).std()

    latest = market.dropna().iloc[-1]

    # ---- Prepare features (same as training format) ----
    features = pd.DataFrame([{
        "Daily_Return": latest["Daily_Return"].item(),
        "MA20": latest["MA20"].item(),
        "MA50": latest["MA50"].item(),
        "Volatility": latest["Volatility"].item()
    }])

    prediction = model.predict(features)[0]

    # ---- Suggest Assets ----
    if prediction == 1:
        market_status = "Bullish"
        suggested_assets = ["NIFTY 50 ETF", "Banking Leaders", "IT Leaders"]
    else:
        market_status = "Bearish"
        suggested_assets = ["Gold ETF", "Silver ETF", "Defensive Allocation"]

    return jsonify({
        "market_status": market_status,
        "suggested_assets": suggested_assets,
        "user_profile": {
            "investment_type": investment_type,
            "amount": amount,
            "age": age,
            "risk": risk,
            "horizon": horizon
        }
    })


# ============================================================
# 📊 Market Data API (Chart + Strength + Allocation)
# ============================================================
@app.route("/market-data", methods=["GET"])
@app.route("/market-data", methods=["GET"])
def market_data():

    nifty = yf.download("^NSEI", period="3mo", interval="1d")

    # ---- Fix MultiIndex column issue ----
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)

    nifty["MA20"] = nifty["Close"].rolling(20).mean()
    nifty["MA50"] = nifty["Close"].rolling(50).mean()

    nifty = nifty.dropna()

    chart_data = {
        "dates": nifty.index.strftime("%Y-%m-%d").tolist(),
        "close": nifty["Close"].round(2).values.tolist(),
        "ma20": nifty["MA20"].round(2).values.tolist(),
        "ma50": nifty["MA50"].round(2).values.tolist(),
    }

    strength = (nifty["MA20"].iloc[-1] - nifty["MA50"].iloc[-1]) / nifty["MA50"].iloc[-1]

    if strength > 0.02:
        market_strength = "Strong"
        allocation = {"Equity": 70, "Gold": 10, "Cash": 20}
    elif strength > -0.02:
        market_strength = "Neutral"
        allocation = {"Equity": 40, "Gold": 30, "Cash": 30}
    else:
        market_strength = "Weak"
        allocation = {"Equity": 20, "Gold": 50, "Cash": 30}

    return jsonify({
        "chart": chart_data,
        "strength": market_strength,
        "allocation": allocation
    })


if __name__ == "__main__":
    app.run(debug=True)