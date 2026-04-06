from flask import Flask, request, jsonify
import requests
import joblib
import pandas as pd

app = Flask(__name__)

# --- CONFIG & SECURITY ---
MY_PASSWORD = "KolkataProject2026"  # Your security key
API_KEY = '8ef757584917bd412eb89b51dc5130d8'

# Load your models
model = joblib.load('flight_delay_model.pkl')
le_airline = joblib.load('airline_encoder.pkl')
le_airport = joblib.load('airport_encoder.pkl')

@app.route('/predict_live', methods=['GET'])
def predict_live():
    # 1. THE PASSWORD GATE
    # Checks if the user provided the correct key in the headers
    if request.headers.get("X-API-KEY") != MY_PASSWORD:
        return jsonify({"error": "Unauthorized. Access Denied."}), 401

    # 2. FETCH LIVE DATA
    url = f"http://api.aviationstack.com/v1/flights?access_key={API_KEY}&dep_iata=CCU"
    response = requests.get(url)
    data = response.json().get('data', [])
    
    results = []
    targets = ['DELHI', 'MUMBAI', 'CHENNAI']

    for f in data:
        # Safety checks to prevent the 'NoneType' error
        if f.get('arrival') and f['arrival'].get('airport'):
            dest = f['arrival']['airport'].upper()
            if any(city in dest for city in targets):
                try:
                    airline = f['airline']['name']
                    dep_time = f['departure']['scheduled']
                    hour = int(dep_time.split('T')[1].split(':')[0])
                    
                    # Prepare data for prediction
                    a_id = le_airline.transform([airline])[0]
                    o_id = le_airport.transform(['KOLKATA'])[0]
                    d_id = le_airport.transform([dest])[0]
                    
                    df = pd.DataFrame([[a_id, o_id, d_id, hour, hour+2, 7]], 
                                     columns=['airline_id', 'origin_id', 'destination_id', 'dep_hour', 'arr_hour', 'days_count'])
                    
                    pred = model.predict(df)[0]
                    results.append({
                        "flight": f['flight']['iata'],
                        "destination": dest,
                        "predicted_delay": f"{pred:.2f} min"
                    })
                except:
                    continue

    return jsonify({"status": "success", "live_predictions": results})

if __name__ == '__main__':
    app.run(port=5000)