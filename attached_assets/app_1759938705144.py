from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# ------------------------------
# Load trained models
# ------------------------------
crop_model = pickle.load(open("models/crop_model.pkl", "rb"))
yield_model = pickle.load(open("models/yield_model.pkl", "rb"))

# ------------------------------
# HOME PAGE
# ------------------------------
@app.route('/')
def home():
    return render_template('index.html')

# ------------------------------
# CROP RECOMMENDATION
# ------------------------------
@app.route('/crop', methods=['POST'])
def crop_recommendation():
    try:
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])
        temperature = float(request.form['temperature'])

        # Arrange input as 2D array
        features = np.array([[N, P, K, temperature, rainfall]])  # <- features order must match training
        prediction = crop_model.predict(features)[0]

        return render_template('result.html',
                               title="Crop Recommendation",
                               result=f"🌱 Recommended Crop: {prediction}")
    except Exception as e:
        return render_template('result.html',
                               title="Crop Recommendation",
                               result=f"❌ Error: {e}")

# ------------------------------
# YIELD ESTIMATION
# ------------------------------
@app.route('/yield', methods=['POST'])
def yield_estimation():
    try:
        # Collect numeric inputs
        year = int(request.form.get('year', 2025))
        area = float(request.form.get('area', 1))
        rainfall = float(request.form.get('rainfall', 0))
        fertilizer = float(request.form.get('fertilizer', 0))
        pesticide = float(request.form.get('pesticide', 0))

        # Collect categorical inputs
        crop = request.form.get('crop', '').strip()
        season = request.form.get('season', '').strip()
        state = request.form.get('state', '').strip()

        # Build input dictionary
        input_dict = {
            "Crop_Year": year,
            "Area": area,
            "Annual_Rainfall": rainfall,
            "Fertilizer": fertilizer,
            "Pesticide": pesticide,
        }

        # Add one-hot encoded categorical variables
        model_features = yield_model.feature_names_in_

        for col in model_features:
            if col.startswith("Crop_") and col == f"Crop_{crop}":
                input_dict[col] = 1
            elif col.startswith("Season_") and col == f"Season_{season}":
                input_dict[col] = 1
            elif col.startswith("State_") and col == f"State_{state}":
                input_dict[col] = 1
            else:
                if col not in input_dict:
                    input_dict[col] = 0

        # Convert to DataFrame
        input_df = pd.DataFrame([input_dict])
        input_df = input_df.reindex(columns=model_features, fill_value=0)

        # Make prediction
        prediction = yield_model.predict(input_df)[0]

        return render_template('result.html',
                               title="Yield Estimation",
                               result=f"🌾 Estimated Yield: {prediction:.2f} tons/ha")
    except Exception as e:
        return render_template('result.html',
                               title="Yield Estimation",
                               result=f"❌ Error: {e}")

# ------------------------------
# ABOUT PAGE
# ------------------------------
@app.route('/about')
def about():
    return render_template('result.html',
                           title="About",
                           result="This project recommends crops and estimates yield using ML models.")

# ------------------------------
# RUN
# ------------------------------
if __name__ == '__main__':
    app.run(debug=True)
