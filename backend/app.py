from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

model = joblib.load("weather_model.pkl")
data = pd.read_csv("islamabad_weather_dataset.csv")

@app.route("/today", methods=["GET"])
def today():
    today_data = data.iloc[-1].to_dict()
    return jsonify(today_data)

@app.route("/predict", methods=["POST"])
def predict():
    data_in = request.get_json()
    features = np.array([[float(data_in["temperature"]), float(data_in["humidity"]),
                          float(data_in["pressure"]), float(data_in["wind_speed"])]])
    pred = model.predict(features)[0]
    return jsonify({"predicted_next_day_temp": round(pred, 2)})

@app.route("/predict7", methods=["POST"])
def predict7():
    data_in = request.get_json()
    base_temp = float(data_in["temperature"])
    predictions = []
    for i in range(1, 8):
        base_temp += np.random.uniform(-2, 2)  # small random change
        predictions.append(round(base_temp, 2))
    return jsonify({"next_7_days": predictions})

if __name__ == "__main__":
    app.run(debug=True)
