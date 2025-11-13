# =====================================================
# 🏠 Indian Housing Price Prediction (Tier 1 & 2 only) – v14
# =====================================================

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# -----------------------------
# 1. Load dataset
# -----------------------------
file_path = "Perfect_Indian_Housing_Dataset_v7.csv"  # use the corrected dataset
df = pd.read_csv(file_path)

print("\n✅ Dataset loaded successfully!")
print(f"Rows before filtering: {len(df)}")

# -----------------------------
# 2. Clean up columns
# -----------------------------
df.columns = [c.strip().lower() for c in df.columns]
for col in ['mainroad', 'airconditioning', 'prefarea', 'furnishingstatus', 'city', 'location']:
    df[col] = df[col].astype(str).str.lower().str.strip()

# -----------------------------
# 3. Keep only Tier 1 & 2 cities
# -----------------------------
allowed_cities = [
    "mumbai", "delhi", "bangalore", "gurugram",
    "pune", "hyderabad", "chennai", "noida",
    "jaipur", "lucknow", "ahmedabad", "indore", "kolkata"
]
df = df[df["city"].isin(allowed_cities)].reset_index(drop=True)

print(f"✅ Remaining cities: {sorted(df['city'].unique().tolist())}")
print(f"✅ Rows after filtering: {len(df)}")

# -----------------------------
# 4. Feature/target separation
# -----------------------------
X = df.drop(columns=["price"])
y = df["price"]

# -----------------------------
# 5. One-hot encode categorical columns
# -----------------------------
X = pd.get_dummies(X, drop_first=False)
model_columns = X.columns.tolist()

# -----------------------------
# 6. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 7. Train RandomForest
# -----------------------------
print("\n🚀 Training RandomForest model on Tier 1 & 2 cities...")
model = RandomForestRegressor(
    n_estimators=400,
    max_depth=25,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# -----------------------------
# 8. Evaluate performance
# -----------------------------
y_pred = model.predict(X_test)
r2 = model.score(X_test, y_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\n✅ MODEL TRAINED SUCCESSFULLY")
print(f"Test R²: {r2:.3f}")
print(f"RMSE: ₹{rmse:,.0f}")
print(f"MAE: ₹{mae:,.0f}")

# -----------------------------
# 9. Save model and columns
# -----------------------------
with open("house_price_model_v14.pkl", "wb") as f:
    pickle.dump(model, f)
with open("model_columns_v14.pkl", "wb") as f:
    pickle.dump(model_columns, f)

print("\n💾 Model saved successfully as v14!")
print("✅ Use predict_house_price_v14.py for predictions.")
