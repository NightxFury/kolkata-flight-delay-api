import requests
import joblib
import pandas as pd

# 1. SETUP
API_KEY = '8ef757584917bd412eb89b51dc5130d8' 
BASE_URL = "http://api.aviationstack.com/v1/flights"

# 2. LOAD MODELS (Ensure these .pkl files are in the same folder)
try:
    model = joblib.load('flight_delay_model.pkl')
    le_airline = joblib.load('airline_encoder.pkl')
    le_airport = joblib.load('airport_encoder.pkl')
except Exception as e:
    print(f"❌ Model Load Error: {e}. Make sure .pkl files are in this folder!")

def run_live_prediction():
    params = {'access_key': API_KEY, 'dep_iata': 'CCU'}
    print("📡 Connecting to Kolkata Airport Live Feed...")
    
    try:
        response = requests.get(BASE_URL, params=params)
        flights = response.json().get('data', [])
        
        targets = ['DELHI', 'MUMBAI', 'CHENNAI']
        found_any = False

        for f in flights:
            try:
                # 🛡️ THE SAFETY CHECK: Skip if arrival or airport data is missing
                if not f.get('arrival') or f['arrival'].get('airport') is None:
                    continue
                
                dest = str(f['arrival']['airport']).upper()
                
                if any(city in dest for city in targets):
                    found_any = True
                    airline = f['airline']['name']
                    dep_time = f['departure']['scheduled']
                    hour = int(dep_time.split('T')[1].split(':')[0])

                    # Translate and Predict
                    a_id = le_airline.transform([airline])[0]
                    o_id = le_airport.transform(['KOLKATA'])[0]
                    d_id = le_airport.transform([dest])[0]

                    input_df = pd.DataFrame([[a_id, o_id, d_id, hour, hour+2, 7]], 
                                            columns=['airline_id', 'origin_id', 'destination_id', 'dep_hour', 'arr_hour', 'days_count'])
                    
                    prediction = model.predict(input_df)[0]
                    print(f"✈️  LIVE: {airline} | Kolkata -> {dest} | Delay: {prediction:.2f} mins")
            except Exception:
                # Skip any flight that causes a calculation error
                continue

        if not found_any:
            print("⚠️  Connected! No live flights to Delhi/Mumbai/Chennai found right now.")

    except Exception as e:
        print(f"❌ Connection Error: {e}")

if __name__ == "__main__":
    run_live_prediction()