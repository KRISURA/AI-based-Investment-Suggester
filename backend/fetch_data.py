import yfinance as yf

assets = {
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "GOLD": "GC=F",
    "SILVER": "SI=F"
}

for name, symbol in assets.items():
    print(f"Downloading {name} data...")
    data = yf.download(symbol, start="2015-01-01")
    data.to_csv(f"data/{name}.csv")

print("All data downloaded!")
