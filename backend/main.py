import os
import json
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure correct working directory
DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(DIR)

# Auto-train model if it doesn't exist
if not os.path.exists("model.joblib") or not os.path.exists("metrics.json"):
    print("Model assets missing. Running train.py to initialize...")
    try:
        from train import train_model
        train_model()
    except Exception as e:
        print(f"Error training model: {e}")

# Load model assets
try:
    assets = joblib.load("model.joblib")
    model = assets["model"]
    scaler = assets["scaler"]
    feature_names = assets["feature_names"]
except Exception as e:
    print(f"Failed to load model.joblib: {e}")
    model, scaler, feature_names = None, None, []

# Load training metrics
try:
    with open("metrics.json", "r") as f:
        metrics_data = json.load(f)
except Exception as e:
    print(f"Failed to load metrics.json: {e}")
    metrics_data = {}

# FastAPI App Setup
app = FastAPI(
    title="CardioGuard AI - ML API",
    description="API for predicting heart disease risk using a Random Forest Classifier",
    version="1.0.0"
)

# Enable CORS for the React frontend (running on localhost:5173, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In development, allow all. In production, restrict.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request schemas
class HeartDataInput(BaseModel):
    age: float = Field(..., ge=1, le=120, description="Age in years")
    sex: float = Field(..., ge=0, le=1, description="Sex (1 = male, 0 = female)")
    cp: float = Field(..., ge=1, le=4, description="Chest pain type (1: typ angina, 2: atyp angina, 3: non-anginal, 4: asympt)")
    trestbps: float = Field(..., ge=50, le=250, description="Resting blood pressure (mmHg)")
    chol: float = Field(..., ge=80, le=600, description="Serum cholesterol (mg/dl)")
    fbs: float = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)")
    restecg: float = Field(..., ge=0, le=2, description="Resting ECG results")
    thalach: float = Field(..., ge=50, le=250, description="Maximum heart rate achieved")
    exang: float = Field(..., ge=0, le=1, description="Exercise induced angina (1 = yes, 0 = no)")
    oldpeak: float = Field(..., ge=0.0, le=10.0, description="ST depression induced by exercise")
    slope: float = Field(..., ge=1, le=3, description="Slope of peak exercise ST segment")
    ca: float = Field(..., ge=0, le=4, description="Number of major vessels colored by fluoroscopy (0-3)")
    thal: float = Field(..., ge=3, le=7, description="Thalassemia (3: normal, 6: fixed, 7: reversable)")

# Baseline average profile for low risk references
BASELINE_PROFILE = {
    "age": 54.0,
    "sex": 0.0,      # female (lower baseline risk in Cleveland dataset)
    "cp": 1.0,       # typical angina (lower risk than asymptomatic)
    "trestbps": 120.0,
    "chol": 200.0,
    "fbs": 0.0,      # normal blood sugar
    "restecg": 0.0,  # normal ECG
    "thalach": 150.0,# good max heart rate (higher is protective)
    "exang": 0.0,    # no exercise angina
    "oldpeak": 0.0,  # no ST depression
    "slope": 1.0,    # upsloping ST segment
    "ca": 0.0,       # 0 major vessels colored
    "thal": 3.0      # normal thalassemia test
}

@app.get("/health")
def health_check():
    """Simple health check endpoint."""
    return {"status": "healthy", "model_loaded": model is not None}

@app.get("/metrics")
def get_metrics():
    """Returns classification metrics and overall feature importances."""
    if not metrics_data:
        raise HTTPException(status_code=500, detail="Metrics not available")
    return metrics_data

@app.post("/predict")
def predict_risk(data: HeartDataInput):
    """Predicts heart disease risk and calculates explainable factor contributions."""
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model is not trained or loaded")
    
    try:
        # Convert input Pydantic model to list in the exact feature order
        input_dict = data.dict()
        input_vector = [input_dict[name] for name in feature_names]
        
        # Scale and predict target probability
        input_scaled = scaler.transform([input_vector])
        risk_probability = float(model.predict_proba(input_scaled)[0][1])
        prediction_class = int(model.predict(input_scaled)[0])
        
        # Compute marginal feature contributions (explainability)
        contributions = []
        for i, name in enumerate(feature_names):
            # Create a clone of the input vector
            modified_vector = input_vector.copy()
            # Replace the current feature under study with its baseline (low-risk/normal) value
            modified_vector[i] = BASELINE_PROFILE[name]
            
            # Predict probability with this feature normalized to baseline
            modified_scaled = scaler.transform([modified_vector])
            modified_proba = float(model.predict_proba(modified_scaled)[0][1])
            
            # The contribution is the change in risk caused by the user's deviation from baseline
            change = risk_probability - modified_proba
            
            contributions.append({
                "feature": name,
                "user_value": input_dict[name],
                "baseline_value": BASELINE_PROFILE[name],
                "risk_contribution": float(change)
            })
            
        # Sort contributions by absolute impact (highest impact first)
        contributions = sorted(contributions, key=lambda x: abs(x["risk_contribution"]), reverse=True)
        
        return {
            "risk_score": risk_probability,
            "prediction": prediction_class,
            "risk_level": "High" if risk_probability >= 0.7 else "Moderate" if risk_probability >= 0.3 else "Low",
            "contributions": contributions
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
