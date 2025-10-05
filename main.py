import os
import json
import re
import joblib
import pandas as pd
import numpy as np
import io # New import to read string data
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import google.generativeai as genai

# --- 1. SETUP AND CONFIGURATION ---
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Please set it in your .env file.")
genai.configure(api_key=api_key)

app = FastAPI(
    title="Exoplanet Detection API 🪐",
    description="An API to predict exoplanet candidates and have Gemini present interesting real-world examples.",
    version="3.0.0" # Version bump for new feature!
)

# --- 2. REAL KEPLER DATA ---
# The data you provided is stored here as a string
kepler_data_string = """
kepid kepoi_name kepler_name koi_disposition koi_pdisposition koi_score koi_fpflag_nt koi_fpflag_ss koi_fpflag_co koi_fpflag_ec koi_period koi_period_err1 koi_period_err2 koi_time0bk koi_time0bk_err1 koi_time0bk_err2 koi_impact koi_impact_err1 koi_impact_err2 koi_duration koi_duration_err1 koi_duration_err2 koi_depth koi_depth_err1 koi_depth_err2 koi_prad koi_prad_err1 koi_prad_err2 koi_teq koi_insol koi_insol_err1 koi_insol_err2 koi_model_snr koi_tce_plnt_num koi_tce_delivname koi_steff koi_steff_err1 koi_steff_err2 koi_slogg koi_slogg_err1 koi_slogg_err2 koi_srad koi_srad_err1 koi_srad_err2 ra dec koi_kepmag
10797460 K00752.01 Kepler-227_b CONFIRMED CANDIDATE 1.000 0 0 0 0 9.48803557 0.00002775 -0.00002775 170.53875 0.00216 -0.00216 0.146 0.318 -0.146 2.9575 0.0819 -0.0819 615.8 19.5 -19.5 2.26 0.26 -0.15 793 93.59 29.45 -16.65 35.8 1 q1_q17_dr25_tce 5455 81 -81 4.467 0.064 -0.096 0.927 0.105 -0.061 291.93423 48.141651 15.347
10797460 K00752.02 Kepler-227_c CONFIRMED CANDIDATE 0.969 0 0 0 0 54.41838270 0.00024790 -0.00024790 162.51384 0.00352 -0.00352 0.586 0.059 -0.443 4.5070 0.1160 -0.1160 874.8 35.5 -35.5 2.83 0.32 -0.19 443 9.11 2.87 -1.62 25.8 2 q1_q17_dr25_tce 5455 81 -81 4.467 0.064 -0.096 0.927 0.105 -0.061 291.93423 48.141651 15.347
10811496 K00753.01 NA CANDIDATE CANDIDATE 0.000 0 0 0 0 19.89913995 0.00001494 -0.00001494 175.850252 0.000581 -0.000581 0.969 5.126 -0.077 1.7822 0.0341 -0.0341 10829.0 171.0 -171.0 14.60 3.92 -1.31 638 39.30 31.04 -10.49 76.3 1 q1_q17_dr25_tce 5853 158 -176 4.544 0.044 -0.176 0.868 0.233 -0.078 297.00482 48.134129 15.436
10848459 K00754.01 NA FALSE_POSITIVE FALSE_POSITIVE 0.000 0 1 0 0 1.73695245 0.00000026 -0.00000026 170.307565 0.000115 -0.000115 1.276 0.115 -0.092 2.4064 0.0054 -0.0054 8079.2 12.8 -12.8 33.46 8.50 -2.83 1395 891.96 668.95 -230.35 505.6 1 q1_q17_dr25_tce 5805 157 -174 4.564 0.053 -0.168 0.791 0.201 -0.067 285.53461 48.285210 15.597
10854555 K00755.01 Kepler-664_b CONFIRMED CANDIDATE 1.000 0 0 0 0 2.52559178 0.00000376 -0.00000376 171.59555 0.00113 -0.00113 0.701 0.235 -0.478 1.6545 0.0420 -0.0420 603.3 16.9 -16.9 2.75 0.88 -0.35 1406 926.16 874.33 -314.24 40.9 1 q1_q17_dr25_tce 6031 169 -211 4.438 0.070 -0.210 1.046 0.334 -0.133 288.75488 48.226200 15.509
11446443 K00001.01 Kepler-1_b CONFIRMED CANDIDATE 0.811 0 0 0 0 2.47061338 0.00000003 -0.00000003 122.763305 0.000009 -0.000009 0.818 0.001 -0.001 1.7432 0.0011 -0.0011 14231.0 4.2 -4.2 13.04 0.51 -0.51 1339 761.46 106.21 -95.76 4304.3 1 q1_q17_dr25_tce 5820 78 -78 4.457 0.024 -0.024 0.964 0.038 -0.038 286.80847 49.316399 11.338
10666592 K00002.01 Kepler-2_b CONFIRMED CANDIDATE 1.000 0 1 0 0 2.20473542 0.00000004 -0.00000004 121.358542 0.000016 -0.000016 0.224 0.159 -0.216 3.8886 0.0020 -0.0020 6674.7 1.7 -1.7 16.10 0.81 -0.91 2048 4148.92 651.59 -654.46 5945.9 1 q1_q17_dr25_tce 6440 76 -89 4.019 0.033 -0.027 1.952 0.099 -0.110 292.24728 47.969521 10.463
6922244 K00010.01 Kepler-8_b CONFIRMED CANDIDATE 0.998 0 0 0 0 3.52249843 0.00000020 -0.00000020 121.119423 0.000047 -0.000047 0.631 0.007 -0.007 3.1984 0.0065 -0.0065 9145.7 6.6 -6.6 14.59 1.11 -1.11 1521 1264.67 307.23 -276.48 1741.5 1 q1_q17_dr25_tce 6225 112 -137 4.169 0.055 -0.045 1.451 0.110 -0.110 281.28812 42.451080 13.563
3832474 K00806.01 Kepler-30_d CONFIRMED CANDIDATE 1.000 0 0 0 0 143.20630470 0.00023480 -0.00023480 154.23552 0.00130 -0.00130 0.379 0.073 -0.273 8.9302 0.0961 -0.0961 10566.0 82.4 -82.4 8.90 0.82 -0.38 308 2.14 0.59 -0.35 138.8 2 q1_q17_dr25_tce 5485 98 -120 4.556 0.014 -0.081 0.867 0.079 -0.037 285.28363 38.947281 15.403
5436502 K00834.01 Kepler-238_e CONFIRMED CANDIDATE 0.999 0 0 0 0 23.65369415 0.00001748 -0.00001748 171.376107 0.000603 -0.000603 0.008 0.169 -0.008 8.2183 0.0210 -0.0210 3341.8 13.2 -13.2 7.89 1.38 -1.52 731 67.65 33.37 -26.59 266.3 1 q1_q17_dr25_tce 5739 114 -103 4.191 0.162 -0.108 1.384 0.242 -0.266 287.89713 40.637821 15.084
"""

# --- 3. LOAD MODEL, SCALER, AND DATASET AT STARTUP ---
model_cache = {}
FEATURE_ORDER = [
    'koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec',
    'koi_model_snr', 'koi_depth', 'koi_duration', 'koi_period', 'koi_teq'
]

@app.on_event("startup")
def load_assets():
    """Load all assets: ML model, scaler, and the Kepler dataset."""
    print("🚀 Loading all assets...")
    try:
        # Load model and scaler
        model_cache['model'] = joblib.load('exoplanet_model.joblib')
        model_cache['scaler'] = joblib.load('scaler.joblib')
        
        # Load the Kepler dataset from the string into a pandas DataFrame
        # Use StringIO to treat the string as a file
        data_io = io.StringIO(kepler_data_string)
        # Use delim_whitespace=True to handle multiple spaces as separators
        kepler_df = pd.read_csv(data_io, delim_whitespace=True, on_bad_lines='skip')
        model_cache['kepler_df'] = kepler_df
        
        print("✅ Model, scaler, and Kepler dataset loaded successfully.")
        print(f"   - Loaded {len(kepler_df)} real exoplanet candidates.")
        
    except FileNotFoundError:
        print("❌ ERROR: Model or scaler files not found.")
        model_cache['model'] = None
        model_cache['scaler'] = None
    except Exception as e:
        print(f"❌ ERROR loading assets: {e}")


# --- 4. DEFINE DATA MODELS (PYDANTIC) ---
class ExoplanetFeatures(BaseModel):
    koi_fpflag_nt: int
    koi_fpflag_ss: int
    koi_fpflag_co: int
    koi_fpflag_ec: int
    koi_model_snr: float
    koi_depth: float
    koi_duration: float
    koi_period: float
    koi_teq: float

# --- 5. HELPER FUNCTION FOR PREDICTION ---
def run_prediction(features_dict: dict):
    # (Same function as before, no changes needed)
    if not model_cache.get('model') or not model_cache.get('scaler'):
        return {"error": "Model not loaded"}
    input_df = pd.DataFrame([features_dict], columns=FEATURE_ORDER)
    scaled_features = model_cache['scaler'].transform(input_df)
    model = model_cache['model']
    prediction = model.predict(scaled_features)[0]
    probabilities = model.predict_proba(scaled_features)[0]
    prediction_label = "PLANET CANDIDATE" if prediction == 1 else "FALSE POSITIVE"
    confidence = float(probabilities[prediction])
    return {
        "prediction": prediction_label,
        "confidence": f"{confidence:.4f}",
        "is_planet_candidate": bool(prediction == 1)
    }

# --- 6. API ENDPOINTS ---
@app.get("/", tags=["Status"])
def read_root():
    return {"status": "✅ API is running"}

# --- NEW CURATION ENDPOINT ---
@app.get("/present_interesting_candidate", tags=["Curation"])
def present_interesting_candidate(category: str = "earth-like"):
    """
    Asks Gemini to select an interesting candidate from the real Kepler dataset
    based on a requested category.
    
    Available categories: earth-like, gas-giant, multi-planet-system, confirmed, 
    candidate, false-positive, unusual.
    """
    kepler_df = model_cache.get('kepler_df')
    if kepler_df is None:
        raise HTTPException(status_code=500, detail="Kepler dataset not loaded.")
        
    # Take a random sample of the data to keep the prompt concise
    sample_df = kepler_df.sample(n=min(30, len(kepler_df)))
    # Convert the sample to a markdown table for the prompt
    data_for_prompt = sample_df.to_markdown(index=False)

    prompt = f"""
    You are an expert astrophysicist. Below is a sample of exoplanet data from the Kepler mission.
    Your task is to analyze this data and select the single most interesting candidate that fits the category: '{category}'.
    
    Data Sample:
    {data_for_prompt}
    
    Instructions:
    1. From the data sample, choose the best example that matches the category '{category}'.
    2. Present your chosen candidate's data as a single, valid JSON object. Do not include any text before or after the JSON.
    3. In your chosen JSON object, add a new key called "commentary" where you briefly explain in one or two sentences *why* this candidate is interesting or fits the category.
    """
    
    try:
        model = genai.GenerativeModel('models/gemini-pro-latest')
        response = model.generate_content(prompt)
        
        # Clean the response to get just the JSON
        json_text = response.text.strip().replace("```json", "").replace("```", "")
        selected_candidate = json.loads(json_text)
        
        # Now, run our local prediction on the candidate Gemini chose
        # Ensure that all required features are present before predicting
        if all(key in selected_candidate for key in FEATURE_ORDER):
            prediction_result = run_prediction(selected_candidate)
            selected_candidate['our_model_evaluation'] = prediction_result
        else:
            selected_candidate['our_model_evaluation'] = {"error": "Missing required features for evaluation."}
            
        return selected_candidate
        
    except Exception as e:
        print(f"ERROR during Gemini curation: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get curated candidate. Details: {e}")


# We can keep the other endpoints for direct prediction and generation if desired
@app.post("/predict", tags=["Prediction"])
def predict_exoplanet(features: ExoplanetFeatures):
    prediction_result = run_prediction(features.dict())
    if "error" in prediction_result:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    return {**prediction_result, "input_features": features.dict()}

@app.get("/generate_and_evaluate_mixed_data", tags=["Data Generation"])
def generate_and_evaluate_mixed_data(count: int = 5):
    # This endpoint remains unchanged and still works as before
    prompt = f"""
    Generate a valid JSON array of {count} objects.
    Each object must be a dictionary representing a potential exoplanet signal.
    Create a mix of signals: some should look like very promising "PLANET CANDIDATES" (all koi_fpflag flags set to 0, reasonable koi_depth and koi_model_snr) 
    and others should look like convincing "FALSE POSITIVES" (one or more koi_fpflag flags set to 1).
    Each object must contain these exact keys: {", ".join(FEATURE_ORDER)}.
    The values for the keys must be plausible numbers.
    Also include a "scenario" key describing the signal type (e.g., "Promising Earth-sized Candidate", "Eclipsing Binary Star").
    Your entire response must only be the raw JSON array, starting with '[' and ending with ']'.
    """
    try:
        model = genai.GenerativeModel('models/gemini-pro-latest')
        response = model.generate_content(prompt)
        text_response = response.text.strip()
        start = text_response.find('[')
        end = text_response.rfind(']')
        if start != -1 and end != -1:
            json_text = text_response[start:end+1]
            mixed_data = json.loads(json_text)
            for item in mixed_data:
                prediction_result = run_prediction(item)
                item['evaluation'] = prediction_result
            return mixed_data
        else:
            raise ValueError("No valid JSON array found in the API response.")
    except Exception as e:
        print(f"ERROR during API call or processing: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate or evaluate data. Details: {e}")