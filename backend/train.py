import os
import urllib.request
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

# Configuration
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
MODEL_PATH = "model.joblib"
METRICS_PATH = "metrics.json"

FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", 
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]
COLUMN_NAMES = FEATURE_NAMES + ["target"]

def generate_synthetic_data(num_samples=500):
    """Generates realistic synthetic data as a fallback when offline."""
    print("Generating high-quality synthetic heart disease dataset...")
    np.random.seed(42)
    
    # Feature generation with realistic distributions
    age = np.random.normal(54, 9, num_samples).astype(int)
    age = np.clip(age, 29, 77)
    
    sex = np.random.binomial(1, 0.67, num_samples) # 67% male
    
    # cp choices: [1, 2, 3, 4] (typical, atypical, non-anginal, asymptomatic)
    cp = np.random.choice([1, 2, 3, 4], size=num_samples, p=[0.08, 0.16, 0.28, 0.48])
    
    trestbps = np.random.normal(131, 17, num_samples).astype(int)
    trestbps = np.clip(trestbps, 94, 200)
    
    chol = np.random.normal(246, 51, num_samples).astype(int)
    chol = np.clip(chol, 126, 409)
    
    fbs = np.random.binomial(1, 0.15, num_samples) # 15% fasting blood sugar > 120
    
    # restecg choices: [0, 1, 2]
    restecg = np.random.choice([0, 1, 2], size=num_samples, p=[0.49, 0.02, 0.49])
    
    thalach = np.random.normal(149, 23, num_samples).astype(int)
    thalach = np.clip(thalach, 71, 202)
    
    exang = np.random.binomial(1, 0.32, num_samples) # 32% exercise induced angina
    
    oldpeak = np.random.normal(1.0, 1.1, num_samples)
    oldpeak = np.clip(oldpeak, 0.0, 6.2)
    
    # slope choices: [1, 2, 3] (upsloping, flat, downsloping)
    slope = np.random.choice([1, 2, 3], size=num_samples, p=[0.46, 0.45, 0.09])
    
    # ca choices: [0, 1, 2, 3]
    ca = np.random.choice([0, 1, 2, 3], size=num_samples, p=[0.58, 0.21, 0.13, 0.08])
    
    # thal choices: [3, 6, 7] (3=normal, 6=fixed defect, 7=reversable defect)
    thal = np.random.choice([3, 6, 7], size=num_samples, p=[0.54, 0.06, 0.40])
    
    # Scoring to determine probability of heart disease (correlation)
    # Higher score = higher probability of disease
    score = (
        -3.5 
        + 0.03 * (age - 50) 
        + 0.8 * sex 
        + 0.7 * (cp == 4) 
        + 0.012 * (trestbps - 120) 
        + 0.003 * (chol - 220)
        + 0.4 * fbs
        - 0.02 * (thalach - 140)
        + 1.1 * exang
        + 0.75 * oldpeak
        + 0.5 * (slope == 2)
        + 0.9 * ca
        + 1.2 * (thal == 7)
    )
    
    # Logistic function to get probabilities
    probs = 1 / (1 + np.exp(-score))
    
    # Assign binary labels based on probabilities
    target = np.random.binomial(1, probs)
    
    # Create DataFrame
    df = pd.DataFrame({
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
        "target": target
    })
    
    return df

def get_dataset():
    """Fetches real UCI Heart Disease dataset or falls back to synthetic generator."""
    try:
        print(f"Downloading Cleveland Heart Disease dataset from UCI repository...")
        # Direct file download using urllib
        temp_file, _ = urllib.request.urlretrieve(DATA_URL)
        df = pd.read_csv(temp_file, header=None, names=COLUMN_NAMES)
        
        # Replace missing value placeholder '?' with NaN
        df = df.replace('?', np.nan)
        
        # Convert columns to numeric (some might be strings due to '?')
        for col in COLUMN_NAMES:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
        # Impute missing values with median
        df = df.fillna(df.median())
        
        # Convert target values 1, 2, 3, 4 to 1 (presence of heart disease)
        df['target'] = (df['target'] > 0).astype(int)
        
        print(f"Dataset successfully loaded. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Warning: Failed to fetch online dataset: {e}")
        return generate_synthetic_data()

def train_model():
    # 1. Fetch and clean dataset
    df = get_dataset()
    
    X = df[FEATURE_NAMES]
    y = df['target']
    
    # 2. Split into Train & Test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Scale numerical features
    scaler = StandardScaler()
    
    # We fit the scaler on the train features
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Train RandomForestClassifier
    print("Training Random Forest Classifier model...")
    model = RandomForestClassifier(
        n_estimators=150, 
        max_depth=8, 
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train_scaled, y_train)
    
    # 5. Evaluate the model
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = float(np.mean(y_pred == y_test))
    roc_auc = float(roc_auc_score(y_test, y_pred_proba))
    
    report = classification_report(y_test, y_pred, output_dict=True)
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()
    
    # Extract feature importances
    importances = model.feature_importances_
    feature_importances = [
        {"feature": name, "importance": float(imp)}
        for name, imp in zip(FEATURE_NAMES, importances)
    ]
    feature_importances = sorted(feature_importances, key=lambda x: x['importance'], reverse=True)
    
    print(f"Model evaluation complete. Test Accuracy: {accuracy:.4f}, ROC-AUC: {roc_auc:.4f}")
    
    # Save model artifacts
    joblib.dump({
        "model": model,
        "scaler": scaler,
        "feature_names": FEATURE_NAMES
    }, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    
    # Save metrics JSON
    metrics = {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1_score": report["1"]["f1-score"],
        "confusion_matrix": conf_matrix,
        "feature_importances": feature_importances,
        "total_samples": len(df),
        "test_samples": len(y_test)
    }
    
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Evaluation metrics saved to {METRICS_PATH}")

if __name__ == "__main__":
    # Ensure working directory is the backend directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    train_model()
