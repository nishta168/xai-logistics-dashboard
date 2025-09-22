# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib, json, numpy as np, pandas as pd, os
import shap
from typing import Dict, List, Union

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
FEAT_PATH = os.path.join(MODEL_DIR, "feature_names.json")
GLOBAL_PATH = os.path.join(MODEL_DIR, "global_importance.json")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError("Model not found. Run `python train_model.py` first.")

pipe = joblib.load(MODEL_PATH)
with open(FEAT_PATH, "r", encoding="utf-8") as f:
    FEATURE_NAMES = json.load(f)
with open(GLOBAL_PATH, "r", encoding="utf-8") as f:
    GLOBAL_IMPORTANCE = json.load(f)

# Build explainer for the trained estimator
rf = pipe.named_steps["model"]
explainer = shap.TreeExplainer(rf)

app = FastAPI(title="DeliveryTime XAI API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

class PredictPayload(BaseModel):
    # You can send either a dict of raw features (original schema) or a list in the same order
    features: Union[Dict[str, Union[int, float, str]], List[Union[int, float, str]]]

def df_from_payload(payload: PredictPayload) -> pd.DataFrame:
    # Expect original (pre-transform) columns like in training (feature_cols)
    # If dict, it's easiest: one-row DataFrame with those keys.
    if isinstance(payload.features, dict):
        return pd.DataFrame([payload.features])
    # If list, we can't infer original column names reliably; better to use dict in your frontend.
    raise HTTPException(status_code=400, detail="Send features as a dict {feature_name: value}.")

@app.get("/meta")
def meta():
    return {
        "model": "RandomForestRegressor",
        "target": "actual_minutes",
        "transformed_feature_names": FEATURE_NAMES,
        "global_importance": GLOBAL_IMPORTANCE[:15]  # top-15 preview
    }

@app.post("/predict")
def predict(payload: PredictPayload):
    df = df_from_payload(payload)
    try:
        y_hat = pipe.predict(df)[0]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")
    return {"prediction": float(y_hat), "unit": "minutes"}

@app.post("/explain")
def explain(payload: PredictPayload, top_k: int = 10):
    df = df_from_payload(payload)
    try:
        # Transform with preprocessor, then SHAP on transformed features
        X_t = pipe.named_steps["preprocessor"].transform(df)
        shap_vals = explainer.shap_values(X_t)  # shape [1, n_features]
        base_value = float(explainer.expected_value)
        local = shap_vals[0]  # 1 x n_features
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Explanation failed: {e}")

    # Rank by absolute contribution
    order = np.argsort(np.abs(local))[::-1]
    top = [
        {"feature": FEATURE_NAMES[i], "shap": float(local[i])}
        for i in order[:top_k]
    ]
    return {
        "prediction": float(pipe.predict(df)[0]),
        "unit": "minutes",
        "base_value": base_value,
        "local_explanation": top,
        "global_importance": GLOBAL_IMPORTANCE[:max(top_k, 15)]
    }
