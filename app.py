from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model and columns
model = pickle.load(open("house_price_model_v14.pkl", "rb"))
model_columns = pickle.load(open("model_columns_v14.pkl", "rb"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Collect form data
    data = pd.DataFrame({
        'area': [float(request.form['area'])],
        'bedrooms': [int(request.form['bedrooms'])],
        'bathrooms': [int(request.form['bathrooms'])],
        'stories': [int(request.form['stories'])],
        'parking': [int(request.form['parking'])],
        'mainroad': [request.form['mainroad']],
        'airconditioning': [request.form['airconditioning']],
        'prefarea': [request.form['prefarea']],
        'furnishingstatus': [request.form['furnishingstatus']],
        'city': [request.form['city']],
        'location': [request.form['location']]
    })

    # One-hot encode new input
    data = pd.get_dummies(data)

    # Add any missing columns from training
    for col in model_columns:
        if col not in data.columns:
            data[col] = 0

    # Ensure correct order
    data = data[model_columns]

    # Prediction
    raw_price = model.predict(data)[0]

    # Format price (Crore/Lakh)
    def format_price(price):
        if price >= 1e7:
            return f"₹{price/1e7:.2f} Crore"
        elif price >= 1e5:
            return f"₹{price/1e5:.2f} Lakh"
        else:
            return f"₹{price:,.0f}"

    final_price = format_price(raw_price)

    # Pass both formatted and raw numeric price for animation
    return render_template("result.html", price=final_price, raw_price=float(raw_price))


if __name__ == "__main__":
    app.run(debug=True)
