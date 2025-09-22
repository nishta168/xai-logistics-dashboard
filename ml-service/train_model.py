# train_model.py
import os, json, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import shap

DATA_PATH = "data/deliveries.csv"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

# 1) Load or synthesize dataset
def load_or_make_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        # Expect columns like: distance_km, traffic_index, weather_severity, pickup_hour, weekday, is_holiday, actual_minutes
        # If your CSV differs, adapt mapping below.
        return df
    # Synthetic, domain-ish data (good enough for demo)
    n = 4000
    rng = np.random.default_rng(42)
    distance_km = rng.uniform(1, 50, n)
    traffic_index = rng.uniform(0, 1, n)                # 0..1
    weather_severity = rng.integers(0, 4, n)            # 0..3
    pickup_hour = rng.integers(0, 24, n)
    weekday = rng.integers(0, 7, n)
    is_holiday = rng.integers(0, 2, n)
    # True minutes ~ base + distance + traffic + weather + hour effects + noise
    minutes = (
        10
        + 1.2 * distance_km
        + 25 * traffic_index
        + 8 * weather_severity
        + 0.6 * np.maximum(0, (pickup_hour - 16))       # evening peak
        + 4 * ((weekday == 0) | (weekday == 5))         # Mon/Fri bump
        + 10 * is_holiday * rng.uniform(0.3, 0.8, n)    # holiday disruptions
        + rng.normal(0, 6, n)
    )
    df = pd.DataFrame({
        "distance_km": distance_km,
        "traffic_index": traffic_index,
        "weather_severity": weather_severity,
        "pickup_hour": pickup_hour,
        "weekday": weekday,
        "is_holiday": is_holiday,
        "actual_minutes": minutes
    })
    return df

df = load_or_make_data()

# 2) Define features/target
target_col = "actual_minutes"
feature_cols = [c for c in df.columns if c != target_col]

X = df[feature_cols].copy()
y = df[target_col].astype(float)

# Cast categorical-like columns (if any) to category for OneHot
# Here: weekday, is_holiday, weather_severity as categories in demo
categorical = []
for col in ["weekday", "is_holiday", "weather_severity"]:
    if col in X.columns:
        X[col] = X[col].astype("category")
        categorical.append(col)

numeric = [c for c in X.columns if c not in categorical]

# 3) Pipeline: preprocess (OHE for cats) + model
preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ],
    remainder="drop"
)

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# 4) Train/test split + fit
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe.fit(X_train, y_train)

# 5) Eval
pred = pipe.predict(X_test)
mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)
print(f"MAE: {mae:.2f} minutes | R^2: {r2:.3f}")

# 6) Get transformed feature names (for explanations)
num_names = numeric
cat_names = []
if categorical:
    ohe = pipe.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(categorical))
feature_names_transformed = list(num_names) + cat_names

# 7) SHAP global importance on a small background
# TreeExplainer works on the trained estimator, using transformed X
rf = pipe.named_steps["model"]
X_bg = pipe.named_steps["preprocessor"].transform(X_train.sample(min(500, len(X_train)), random_state=42))
explainer = shap.TreeExplainer(rf)
shap_vals = explainer.shap_values(X_bg)  # array [n_samples, n_features]
mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)

global_importance = [
    {"feature": fn, "mean_abs_shap": float(v)}
    for fn, v in sorted(zip(feature_names_transformed, mean_abs_shap), key=lambda t: -t[1])
]

# 8) Save artifacts
joblib.dump(pipe, os.path.join(MODEL_DIR, "model.joblib"))
with open(os.path.join(MODEL_DIR, "feature_names.json"), "w", encoding="utf-8") as f:
    json.dump(feature_names_transformed, f, ensure_ascii=False, indent=2)
with open(os.path.join(MODEL_DIR, "global_importance.json"), "w", encoding="utf-8") as f:
    json.dump(global_importance, f, ensure_ascii=False, indent=2)

print("Saved model and SHAP artifacts to 'model/'")
