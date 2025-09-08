import onnxruntime
import joblib
import pandas as pd
import numpy as np
import os
import json
from django.conf import settings

# --- Load All Assets Once on Server Start ---
MODEL_DIR = os.path.join(settings.BASE_DIR, 'app/ml_models')
PREDICTOR_ASSETS = {}

try:
    PREDICTOR_ASSETS['pipeline'] = joblib.load(os.path.join(MODEL_DIR, "loc_aware_preprocessor.gz"))
    with open(os.path.join(MODEL_DIR, 'historical_data_lookup.json'), 'r') as f:
        PREDICTOR_ASSETS['lookup'] = json.load(f)
    PREDICTOR_ASSETS['rain_session'] = onnxruntime.InferenceSession(os.path.join(MODEL_DIR, "loc_aware_rainfall_model.onnx"))
    PREDICTOR_ASSETS['gw_session'] = onnxruntime.InferenceSession(os.path.join(MODEL_DIR, "loc_aware_gw_model.onnx"))
    PREDICTOR_ASSETS['rain_input_name'] = PREDICTOR_ASSETS['rain_session'].get_inputs()[0].name
    PREDICTOR_ASSETS['gw_input_name'] = PREDICTOR_ASSETS['gw_session'].get_inputs()[0].name
    PREDICTOR_ASSETS['seq_length'] = 3
    print("✅ ML models and assets loaded successfully.")
except Exception as e:
    print(f"🚨 Error loading ML assets: {e}")
    PREDICTOR_ASSETS = {}

def get_automated_prediction(state: str, district: str):
    if not PREDICTOR_ASSETS:
        raise RuntimeError("ML assets are not loaded.")

    # Step A: Look up the historical data
    lookup_key = f"{state}_{district}"
    historical_data = PREDICTOR_ASSETS['lookup'].get(lookup_key)
    if not historical_data:
        raise ValueError(f"No historical data found for {district}, {state}.")

    # Step B: Prepare and pre-process the data
    historical_df = pd.DataFrame({
        'Rainfall_mm': historical_data['historical_rain'],
        'WaterLevel_mbgl': historical_data['historical_gw'],
        'state': [state] * 3,
        'district': [district] * 3
    })
    
    pipeline = PREDICTOR_ASSETS['pipeline']
    processed_input_sequence = pipeline.transform(historical_df)
    processed_input_sequence = np.reshape(processed_input_sequence, (1, 3, -1)).astype(np.float32)

    # Step C: Run the chained prediction
    rain_session = PREDICTOR_ASSETS['rain_session']
    predicted_rain_scaled = rain_session.run(None, {PREDICTOR_ASSETS['rain_input_name']: processed_input_sequence})[0]
    
    input_for_gw_model = processed_input_sequence.copy()
    input_for_gw_model[0, -1, 0] = predicted_rain_scaled[0][0]
    
    gw_session = PREDICTOR_ASSETS['gw_session']
    predicted_gw_scaled = gw_session.run(None, {PREDICTOR_ASSETS['gw_input_name']: input_for_gw_model})[0]
    
    # Step D: Un-scale results and calculate depletion
    scaler = pipeline.named_steps['preprocessor'].named_transformers_['num']
    unscaled_predictions = scaler.inverse_transform(np.hstack([predicted_rain_scaled, predicted_gw_scaled]))
    predicted_rain_value = unscaled_predictions[0, 0]
    predicted_gw_value = unscaled_predictions[0, 1]
    
    last_known_gw_level = historical_data['historical_gw'][-1]
    depletion = predicted_gw_value - last_known_gw_level
    
    return {
        "predicted_next_month_rainfall": f"{predicted_rain_value:.2f} mm",
        "estimated_groundwater_level_m": f"{predicted_gw_value:.2f} meters",
        "predicted_depletion": f"{depletion:.2f} meters"
    }