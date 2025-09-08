# predictor_app/predictor.py

import onnxruntime as rt
import joblib
import json
import os
import pandas as pd
from django.conf import settings

# --- Load ML Models and Preprocessing Files ---
# Build paths inside the Django project like this: os.path.join(BASE_DIR, ...)
BASE_DIR = settings.BASE_DIR
MODEL_PATH = os.path.join(BASE_DIR,'app', 'ml_models', 'crop_recommendation_model.onnx')
PREPROCESSOR_PATH = os.path.join(BASE_DIR,'app', 'ml_models', 'crop_preprocessor.gz')
ENCODER_PATH = os.path.join(BASE_DIR,'app', 'ml_models', 'crop_label_encoder.json')

# Load the ONNX inference session.
# Use the appropriate provider; 'CPUExecutionProvider' is a safe default.
sess_options = rt.SessionOptions()
sess = rt.InferenceSession(MODEL_PATH, sess_options=sess_options, providers=['CPUExecutionProvider'])
input_name = sess.get_inputs()[0].name

# Load the preprocessing pipeline and label encoder
preprocessor = joblib.load(PREPROCESSOR_PATH)
with open(ENCODER_PATH) as f:
    encoder_classes = json.load(f)['classes']

# --- Prediction Function ---
def predict_crop(data):
    """
    Takes a dictionary of feature values, preprocesses them, and returns a crop prediction.
    
    Args:
        data (dict): A dictionary containing the feature values.
                     Example: {'groundwater_level': -10.0, 'rainfall_mean_mm': 50.0, 'soil_moisture': 25.0}
    
    Returns:
        str: The predicted crop name.
    """
    try:
        # 1. Convert input data into a DataFrame, as the preprocessor expects it.
        # The order of columns must match the order used during training.
        input_df = pd.DataFrame([data], columns=['groundwater_level', 'rainfall_mean_mm', 'soil_moisture'])
        
        # 2. Preprocess (scale) the input data using the loaded pipeline.
        processed_input = preprocessor.transform(input_df)
        
        # Ensure the data type is float32 for the ONNX model
        processed_input = processed_input.astype('float32')

        # 3. Run inference using the ONNX model.
        # The result is a list containing an array of probabilities.
        result_proba = sess.run(None, {input_name: processed_input})[0]

        # 4. Get the index of the highest probability.
        predicted_index = result_proba.argmax()

        # 5. Decode the index to the crop name using the loaded encoder classes.
        predicted_crop = encoder_classes[predicted_index]

        return predicted_crop

    except Exception as e:
        print(f"🚨 An error occurred during prediction: {e}")
        return "Error: Could not make a prediction."