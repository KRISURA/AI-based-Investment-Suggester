import pandas as pd

# ---- Load CSV (skip extra rows created by yfinance) ----
df = pd.read_csv("data/NIFTY50.csv", skiprows=3, header=None)

# ---- Manually assign correct column names ----
df.columns = ["Date", "Close", "High", "Low", "Open", "Volume"]

# ---- Convert Date column ----
df["Date"] = pd.to_datetime(df["Date"])

# ---- Sort by Date ----
df = df.sort_values("Date")

# ---- Feature Engineering ----

# Daily Return
df["Daily_Return"] = df["Close"].pct_change()

# Moving averages
df["MA20"] = df["Close"].rolling(window=20).mean()
df["MA50"] = df["Close"].rolling(window=50).mean()

# Volatility
df["Volatility"] = df["Daily_Return"].rolling(window=20).std()

# ---- Create Market Trend Label ----
df["Trend"] = 0
df.loc[df["MA20"] > df["MA50"], "Trend"] = 1   # Bullish
df.loc[df["MA20"] < df["MA50"], "Trend"] = -1  # Bearish

# Drop NaN rows created by rolling windows
df = df.dropna()

# Save processed data
df.to_csv("data/processed_market_data.csv", index=False)

print("✅ Data preparation complete!")