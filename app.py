from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SESSION_SECRET', 'crop-yield-prediction-secret-key')

crop_model = pickle.load(open("models/crop_model.pkl", "rb"))
yield_model = pickle.load(open("models/yield_model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/crop', methods=['GET', 'POST'])
def crop_recommendation():
    if request.method == 'POST':
        try:
            N = float(request.form['N'])
            P = float(request.form['P'])
            K = float(request.form['K'])
            temperature = float(request.form['temperature'])
            rainfall = float(request.form['rainfall'])
            ph = float(request.form['ph'])
            
            features = np.array([[N, P, K, temperature, rainfall, ph]])
            prediction = crop_model.predict(features)[0]
            
            return render_template('crop.html', result=prediction)
        except Exception as e:
            return render_template('crop.html', error=str(e))
    
    return render_template('crop.html')

@app.route('/yield', methods=['GET', 'POST'])
def yield_estimation():
    if request.method == 'POST':
        try:
            year = int(request.form.get('year', 2025))
            area = float(request.form.get('area', 1))
            rainfall = float(request.form.get('rainfall', 0))
            fertilizer = float(request.form.get('fertilizer', 0))
            pesticide = float(request.form.get('pesticide', 0))
            
            crop = request.form.get('crop', '').strip()
            season = request.form.get('season', '').strip()
            state = request.form.get('state', '').strip()
            
            input_dict = {
                "crop_year": year,
                "area": area,
                "annual_rainfall": rainfall,
                "fertilizer": fertilizer,
                "pesticide": pesticide,
            }
            
            model_features = yield_model.feature_names_in_
            
            for col in model_features:
                if col.startswith("crop_") and col.lower() == f"crop_{crop.lower()}":
                    input_dict[col] = 1
                elif col.startswith("season_") and col.lower() == f"season_{season.lower()}":
                    input_dict[col] = 1
                elif col.startswith("state_") and col.lower() == f"state_{state.lower()}":
                    input_dict[col] = 1
                else:
                    if col not in input_dict:
                        input_dict[col] = 0
            
            input_df = pd.DataFrame([input_dict])
            input_df = input_df.reindex(columns=model_features, fill_value=0)
            
            prediction = yield_model.predict(input_df)[0]
            
            return render_template('yield.html', result=f"{prediction:.2f}", crop=crop)
        except Exception as e:
            return render_template('yield.html', error=str(e))
    
    return render_template('yield.html')

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    debug_mode = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    app.run(host='0.0.0.0', port=5000, debug=debug_mode)
