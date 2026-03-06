from flask import Flask, request, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# load model
model = pickle.load(open("crypto_volatility_model.pkl", "rb"))

# load dataset for feature calculations
df = pd.read_csv("dataset.csv (1).zip")

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    open_price = float(request.form['Open'])
    high = float(request.form['High'])
    low = float(request.form['Low'])
    close = float(request.form['Close'])
    volume = float(request.form['Volume'])
    market_cap = float(request.form['MarketCap'])

    # append new row
    new_row = {
        "Open": open_price,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": volume,
        "Market Cap": market_cap
    }

    temp_df = df.copy()
    temp_df = pd.concat([temp_df, pd.DataFrame([new_row])], ignore_index=True)

    # FEATURE ENGINEERING

    temp_df['MA7'] = temp_df['Close'].rolling(7).mean()
    temp_df['MA30'] = temp_df['Close'].rolling(30).mean()

    temp_df['Liquidity'] = temp_df['Volume'] / (temp_df['Market Cap'] + 1)

    temp_df['Rolling_Volatility'] = temp_df['Close'].rolling(7).std()

    temp_df['MA20'] = temp_df['Close'].rolling(20).mean()
    temp_df['STD20'] = temp_df['Close'].rolling(20).std()

    temp_df['Upper_Band'] = temp_df['MA20'] + 2 * temp_df['STD20']
    temp_df['Lower_Band'] = temp_df['MA20'] - 2 * temp_df['STD20']

    # ATR
    temp_df['H-L'] = temp_df['High'] - temp_df['Low']
    temp_df['H-PC'] = abs(temp_df['High'] - temp_df['Close'].shift(1))
    temp_df['L-PC'] = abs(temp_df['Low'] - temp_df['Close'].shift(1))

    temp_df['TR'] = temp_df[['H-L', 'H-PC', 'L-PC']].max(axis=1)
    temp_df['ATR'] = temp_df['TR'].rolling(14).mean()

    # get last row features
    row = temp_df.iloc[-1]

    features = np.array([[
        row['Open'], row['High'], row['Low'], row['Close'],
        row['Volume'], row['Market Cap'],
        row['MA7'], row['MA30'],
        row['Liquidity'], row['Rolling_Volatility'],
        row['Upper_Band'], row['Lower_Band'],
        row['ATR']
    ]])

    prediction = model.predict(features)

    return render_template(
        'index.html',
        prediction_text=f"Predicted Volatility: {prediction[0]}"
    )


if __name__ == "__main__":
    app.run(debug=True)