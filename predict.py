# =====================================================
# 🏡 Predict Indian House Prices (ChatGPT Model v14)
# =====================================================

import pandas as pd
import numpy as np
import pickle

# -----------------------------
# 1. Load model + column info
# -----------------------------
with open("house_price_model_v14.pkl", "rb") as f:
    model = pickle.load(f)

with open("model_columns_v14.pkl", "rb") as f:
    model_columns = pickle.load(f)

print("\n✅ Model and column info loaded successfully (v14)!")

# -----------------------------
# 2. Get user input
# -----------------------------
print("\n🏠 Enter House Details for Price Prediction (Tier 1 & 2 Cities Only):\n")

area = float(input("Area (sq ft): "))
bedrooms = int(input("Bedrooms: "))
bathrooms = int(input("Bathrooms: "))
stories = int(input("Stories: "))
parking = int(input("Parking spaces: "))
mainroad = input("Mainroad (yes/no): ").strip().lower()
airconditioning = input("Air conditioning (yes/no): ").strip().lower()
prefarea = input("Preferred area (yes/no): ").strip().lower()
furnishingstatus = input("Furnishing status (furnished/semi-furnished/unfurnished): ").strip().lower()
location = input("Location (prime/standard/outskirts): ").strip().lower()

# ✅ Tier 1 & 2 cities only
city = input(
    "City (mumbai/delhi/bangalore/gurugram/pune/hyderabad/chennai/noida/"
    "jaipur/lucknow/ahmedabad/indore/kolkata): "
).strip().lower()

# -----------------------------
# 3. Create dataframe for input
# -----------------------------
data = pd.DataFrame({
    'area': [area],
    'bedrooms': [bedrooms],
    'bathrooms': [bathrooms],
    'stories': [stories],
    'parking': [parking],
    'mainroad': [mainroad],
    'airconditioning': [airconditioning],
    'prefarea': [prefarea],
    'furnishingstatus': [furnishingstatus],
    'city': [city],
    'location': [location]
})

# -----------------------------
# 4. One-hot encode
# -----------------------------
data = pd.get_dummies(data, drop_first=False)

# Add missing columns (ensure same shape as training)
for col in model_columns:
    if col not in data.columns:
        data[col] = 0

# Match exact column order
data = data[model_columns]

# -----------------------------
# 5. Predict price
# -----------------------------
predicted_price = model.predict(data)[0]

# -----------------------------
# 6. Format nicely
# -----------------------------
def format_price(price):
    if price >= 1e7:
        return f"₹{price/1e7:.2f} Crore"
    elif price >= 1e5:
        return f"₹{price/1e5:.2f} Lakh"
    else:
        return f"₹{price:,.0f}"

print(f"\n💰 Predicted House Price: {format_price(predicted_price)}")

print("\n✅ Prediction complete! This model uses realistic Tier 1 & 2 city pricing (v14).")
