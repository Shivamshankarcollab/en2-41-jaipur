import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

df = pd.read_csv("data/outbreak_history.csv")
df["week_start"] = pd.to_datetime(df["week_start"])
df = df.sort_values(["week_start", "phc_id", "disease"]).reset_index(drop=True)

base_features = [
    "rainfall_lag_2w",
    "avg_temp_c",
    "humidity_pct",
    "cases_lag_1w",
    "cases_lag_2w",
    "opd_fever_footfall",
    "neighbor_cases_lag_1w",
    "population_density",
    "sanitation_waterlog_score",
    "festival_or_migration_flag",
]

diseases = ["Dengue", "Malaria", "Viral Fever"]
for d in diseases:
    col = f"disease_{d.replace(' ', '_')}"
    df[col] = (df["disease"] == d).astype(int)

feature_cols = base_features + [f"disease_{d.replace(' ', '_')}" for d in diseases]

# Time-based split: pehle 80% weeks train, aakhiri 20% weeks test (no future leakage)
unique_weeks = sorted(df["week_start"].unique())
cutoff_week = unique_weeks[int(len(unique_weeks) * 0.8)]

train_df = df[df["week_start"] < cutoff_week]
test_df = df[df["week_start"] >= cutoff_week]

X_train, y_train = train_df[feature_cols], train_df["target_cases"]
X_test, y_test = test_df[feature_cols], test_df["target_cases"]

model = XGBRegressor(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="reg:squarederror",
    random_state=42,
)
model.fit(X_train, y_train)

preds = np.clip(model.predict(X_test), 0, None)
mae = float(mean_absolute_error(y_test, preds))
rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
r2 = float(r2_score(y_test, preds))

artifact = {
    "model": model,
    "features": feature_cols,
    "diseases": diseases,
    "metrics": {"mae": round(mae, 2), "rmse": round(rmse, 2), "r2": round(r2, 4)},
}
joblib.dump(artifact, "models/outbreak_model.pkl")

print("=== XGBoost Outbreak Forecast Trained ===")
print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)}")
print(f"MAE : {mae:.2f} cases/week")
print(f"RMSE: {rmse:.2f} cases/week")
print(f"R2  : {r2:.4f}")
print("Saved -> models/outbreak_model.pkl")

print("\n=== Top Feature Importances ===")
imp_df = pd.DataFrame({
    "feature": feature_cols,
    "importance_pct": model.feature_importances_ * 100,
}).sort_values("importance_pct", ascending=False)
for _, r in imp_df.head(8).iterrows():
    print(f" - {r['feature']:<28s}: {r['importance_pct']:5.1f}%")

# Sanity test: Normal Winter Week vs Monsoon Surge Week (PHC Sanganer, Dengue)
normal = pd.DataFrame([{
    "rainfall_lag_2w": 2.0, "avg_temp_c": 20.0, "humidity_pct": 45.0,
    "cases_lag_1w": 2, "cases_lag_2w": 1, "opd_fever_footfall": 32,
    "neighbor_cases_lag_1w": 2, "population_density": 5200,
    "sanitation_waterlog_score": 0.72, "festival_or_migration_flag": 0,
    "disease_Dengue": 1, "disease_Malaria": 0, "disease_Viral_Fever": 0,
}])[feature_cols]

monsoon = pd.DataFrame([{
    "rainfall_lag_2w": 110.0, "avg_temp_c": 30.0, "humidity_pct": 85.0,
    "cases_lag_1w": 28, "cases_lag_2w": 19, "opd_fever_footfall": 165,
    "neighbor_cases_lag_1w": 30, "population_density": 5200,
    "sanitation_waterlog_score": 0.72, "festival_or_migration_flag": 0,
    "disease_Dengue": 1, "disease_Malaria": 0, "disease_Viral_Fever": 0,
}])[feature_cols]

print("\n=== Sanity Test (PHC Sanganer - Dengue) ===")
print(f"Normal Winter Week  -> Predicted cases: {round(float(np.clip(model.predict(normal)[0], 0, None)))}")
print(f"Monsoon Surge Week  -> Predicted cases: {round(float(np.clip(model.predict(monsoon)[0], 0, None)))}")
