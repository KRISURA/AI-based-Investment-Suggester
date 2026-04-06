import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# ---- Load processed dataset ----
df = pd.read_csv("data/processed_market_data.csv")

# ---- Features & Target ----
features = ["Daily_Return", "MA20", "MA50", "Volatility"]
X = df[features]
y = df["Trend"]

# ---- Train-Test Split ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# ---- Train Model ----
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ---- Accuracy ----
accuracy = model.score(X_test, y_test)
print(f"Model Accuracy: {accuracy:.2f}")

# ---- Save Model ----
joblib.dump(model, "market_model.pkl")

print("✅ Model trained and saved as market_model.pkl")