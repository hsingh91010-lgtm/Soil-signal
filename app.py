import json
from flask import Flask, request, jsonify, render_template 
from flask import send_from_directory
import joblib
import numpy as np
import pandas as pd
from crop_info import CROP_INFO
app = Flask(__name__)

# Load trained crop prediction model
saved = joblib.load("model/crop_model.pkl")
model = saved["model"]
features = saved["features"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict")
def predict_page():
    return render_template("predict.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/performance")
def performance():
    with open("model/metrics.json", "r") as file:
        metrics = json.load(file)

    return render_template("performance.html", metrics=metrics)


@app.route("/confusion-matrix")
def confusion_matrix():
    return send_from_directory("model", "confusion_matrix.png")

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No input data provided"}), 400

        values = []

        for feature in features:
            value = float(data[feature])

            if not np.isfinite(value):
                return jsonify({"error": "Invalid input"}), 400

            
            if feature in ["N", "P", "K", "rainfall"] and value < 0:
                return jsonify({"error": f"{feature} cannot be negative"}), 400

            if feature == "humidity" and not 0 <= value <= 100:
                return jsonify({"error": "Humidity must be between 0 and 100"}), 400

            if feature == "ph" and not 0 <= value <= 14:
                return jsonify({"error": "pH must be between 0 and 14"}), 400

            if feature == "temperature" and value < -273.15:
                return jsonify({"error": "Invalid temperature"}), 400

            values.append(value)


        input_data = pd.DataFrame([values], columns=features)
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        confidence = float(max(probabilities) * 100)

        top_indices = np.argsort(probabilities)[::-1][:3]

        recommendations = [
            {
                "crop": str(model.classes_[i]),
                "confidence": round(float(probabilities[i]) * 100, 2)
            }
            for i in top_indices if probabilities[i] > 0
        ]

        return jsonify({
            "recommended_crop": str(prediction),
            "confidence": round(confidence, 2),
            "recommendations": recommendations,
            "crop_info": CROP_INFO.get(str(prediction).lower(), {})
        })
       

    except (ValueError, KeyError, TypeError):
        return jsonify({
            "error": "Please provide all seven valid soil parameters"
        }), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

