from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

model = joblib.load('heart_readmission_model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # grab form data
        features = [float(x) for x in request.form.values()]
        features = np.array(features).reshape(1, -1)
        scaled = scaler.transform(features)
        prediction = model.predict(scaled)[0]
        output = 'Readmission within 30 days likely' if prediction==1 else 'Low readmission risk'
    except Exception as e:
        output = f"Error: {e}"
    return render_template('index.html', prediction_text=output)

if __name__ == '__main__':
    app.run(debug=True)
