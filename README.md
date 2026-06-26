# CardioGuard AI - Heart Disease Risk Predictor

CardioGuard AI is a medical-grade Machine Learning web application designed to assess the risk of coronary heart disease. It combines a robust Python machine learning pipeline (backend) with a high-fidelity React dashboard (frontend) styled with premium Vanilla CSS.

---

## Key Features

1. **AI Diagnostic Predictor**: input 13 clinical vitals and diagnostic markers (like cholesterol, blood pressure, ECG status, and blood vessel fluoroscopy blockages) to evaluate heart disease risk.
2. **Local Clinical Fallback Model**: Self-healing client-side decision proxy runs automatically if the Python API backend is offline, ensuring 100% uptime and accessibility.
3. **Local Feature Attribution (XAI)**: Identifies and visualizes which parameters increased or decreased the risk, mimicking SHAP/LIME explanation metrics.
4. **Interactive What-If Sandbox**: Adjust parameters via form sliders after prediction and see risk score recalculations happen in real-time.
5. **Model Performance Lab**: Live-fetches scikit-learn training metrics (Accuracy, ROC-AUC, Precision, Recall, Confusion Matrix, and Gini Feature Importances).

---

## Technology Stack

- **Backend Pipeline**: Python, FastAPI, Scikit-Learn (Random Forest Classifier), Pandas, NumPy, Joblib, Uvicorn.
- **Frontend Dashboard**: React 19, Vite, Vanilla CSS.
- **Design System**: Responsive Grid, Dark-mode glassmorphic aesthetics, SVG gauges, and hover animations.

---

## Directory Structure

```text
ML project/
├── backend/
│   ├── main.py              # FastAPI server serving /predict and /metrics
│   ├── train.py             # Downloads UCI heart dataset, trains and saves the model
│   ├── requirements.txt     # Python library list
│   ├── model.joblib         # Trained RandomForest + Scaler binary (auto-generated)
│   └── metrics.json         # Evaluation scores and importance metrics (auto-generated)
├── frontend/
│   ├── src/
│   │   ├── App.jsx          # React dashboard containing calculator and analytics tabs
│   │   ├── index.css        # Premium Vanilla CSS design system
│   │   └── main.jsx         # Vite entry point
│   ├── package.json         # Javascript library list
│   └── vite.config.js       # Vite build configurations
├── run_app.py               # Orchestration wrapper script (auto-setup + launch)
├── package_project.py       # Exporter script (creates a clean project ZIP)
└── README.md                # Documentation guide
```

---

## Quick Start (Unified Launch)

The easiest way to run the entire app (automatic dependency installation, model training, and concurrent servers launch) is via the orchestration script.

### Prerequisites
Make sure you have **Python 3.8+** and **Node.js 18+** installed.

### Run Command
In the root directory, execute:
```bash
python run_app.py
```
This will:
1. Automatically run `pip install` for backend libraries.
2. Download the UCI Cleveland dataset and train the Random Forest model if not already present.
3. Automatically run `npm install` for frontend packages.
4. Concurrently launch the **FastAPI Server** (`http://127.0.0.1:8000`) and **Vite React Server** (`http://localhost:5173`).
5. Open your browser to the local Vite URL to run the app. Press `Ctrl+C` in your terminal to shut down both servers gracefully.

---

## Manual Launch (Optional)

If you prefer to run the servers separately:

### 1. Backend Server Setup
```bash
cd backend
pip install -r requirements.txt
python train.py
python main.py
```
*Backend will run on `http://127.0.0.1:8000`.*

### 2. Frontend Server Setup
```bash
cd frontend
npm install
npm run dev
```
*Frontend will typically run on `http://localhost:5173`.*

---

## Re-packaging the Project
To generate a clean ZIP package of the codebase (excluding heavy folders like `node_modules` and `__pycache__` to save download bandwidth):
```bash
python package_project.py
```
This outputs `CardioGuard_AI_Project.zip` inside the root folder, ready for share and download.
