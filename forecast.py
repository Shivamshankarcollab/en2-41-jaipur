import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "models/outbreak_model.pkl"
PHC_PATH = "data/phc_master.csv"
HISTORY_PATH = "data/outbreak_history.csv"

# Estimated extra medicine units required per predicted weekly case
DEMAND_PER_CASE = {
    "Dengue": {
        "Paracetamol 500mg": 12,
        "ORS Packet": 6,
        "IV Fluid NS 500ml": 2,
    },
    "Malaria": {
        "Artesunate (Antimalarial)": 3,
        "Paracetamol 500mg": 8,
        "ORS Packet": 3,
    },
    "Viral Fever": {
        "Paracetamol 500mg": 10,
        "Azithromycin 500mg": 4,
        "ORS Packet": 2,
    },
}


def load_model_artifact(model_path=MODEL_PATH):
    return joblib.load(model_path)


def load_reference_data(phc_path=PHC_PATH, history_path=HISTORY_PATH):
    phc_df = pd.read_csv(phc_path)
    hist_df = pd.read_csv(history_path)
    hist_df["week_start"] = pd.to_datetime(hist_df["week_start"])
    return phc_df, hist_df


def classify_risk(cases, disease):
    if disease == "Viral Fever":
        if cases >= 38:
            return "High"
        if cases >= 22:
            return "Medium"
        return "Low"
    if cases >= 22:
        return "High"
    if cases >= 10:
        return "Medium"
    return "Low"


def predict_outbreaks(
    mode="latest",
    rainfall_boost=0.0,
    humidity_boost=0.0,
    opd_mult=1.0,
    temp_override=None,
    festival_flag=None,
    model_artifact=None,
    phc_df=None,
    hist_df=None,
):
    if model_artifact is None:
        model_artifact = load_model_artifact()
    if phc_df is None or hist_df is None:
        phc_df, hist_df = load_reference_data()

    model = model_artifact["model"]
    features = model_artifact["features"]
    diseases = model_artifact["diseases"]

    if mode == "monsoon_peak":
        source_df = hist_df[hist_df["week_start"].dt.month.isin([8, 9])].copy()
    else:
        source_df = hist_df.copy()

    latest = (
        source_df.sort_values("week_start")
        .groupby(["phc_id", "disease"], as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    latest = latest.merge(
        phc_df[["phc_id", "phc_name", "lat", "lon"]],
        on="phc_id",
        how="left",
    )

    pred_df = pd.DataFrame()
    pred_df["rainfall_lag_2w"] = np.clip(latest["rainfall_lag_2w"] + rainfall_boost, 0.0, 250.0)
    pred_df["avg_temp_c"] = (
        float(temp_override) if temp_override is not None else latest["avg_temp_c"]
    )
    pred_df["humidity_pct"] = np.clip(latest["humidity_pct"] + humidity_boost, 10.0, 100.0)
    pred_df["cases_lag_1w"] = latest["target_cases"]
    pred_df["cases_lag_2w"] = latest["cases_lag_1w"]
    pred_df["opd_fever_footfall"] = np.round(
        np.clip(latest["opd_fever_footfall"] * opd_mult, 10, None)
    ).astype(int)
    pred_df["neighbor_cases_lag_1w"] = latest["neighbor_cases_lag_1w"]
    pred_df["population_density"] = latest["population_density"]
    pred_df["sanitation_waterlog_score"] = latest["sanitation_waterlog_score"]
    pred_df["festival_or_migration_flag"] = (
        int(festival_flag)
        if festival_flag is not None
        else latest["festival_or_migration_flag"].astype(int)
    )

    for d in diseases:
        col = f"disease_{d.replace(' ', '_')}"
        pred_df[col] = (latest["disease"] == d).astype(int)

    raw_preds = model.predict(pred_df[features])
    predicted_cases = np.round(np.clip(raw_preds, 0, None)).astype(int)

    out = latest[["phc_id", "phc_name", "lat", "lon", "disease", "week_start"]].copy()
    out["week_start"] = out["week_start"].dt.strftime("%Y-%m-%d")
    out["prev_week_cases"] = latest["target_cases"].astype(int)
    out["predicted_cases"] = predicted_cases
    out["change_pct"] = np.where(
        out["prev_week_cases"] > 0,
        np.round((out["predicted_cases"] - out["prev_week_cases"]) / out["prev_week_cases"] * 100, 1),
        np.where(out["predicted_cases"] > 0, 100.0, 0.0),
    )
    out["rainfall_input"] = np.round(pred_df["rainfall_lag_2w"], 1)
    out["opd_input"] = pred_df["opd_fever_footfall"]
    out["risk_level"] = [
        classify_risk(c, d) for c, d in zip(out["predicted_cases"], out["disease"])
    ]

    return out.sort_values("predicted_cases", ascending=False).reset_index(drop=True)


def estimate_medicine_demand(forecast_df):
    rows = []
    for _, row in forecast_df.iterrows():
        med_map = DEMAND_PER_CASE.get(row["disease"], {})
        for med_name, units_per_case in med_map.items():
            rows.append({
                "phc_id": row["phc_id"],
                "phc_name": row["phc_name"],
                "medicine_name": med_name,
                "extra_weekly_units": int(row["predicted_cases"] * units_per_case),
            })

    demand_df = (
        pd.DataFrame(rows)
        .groupby(["phc_id", "phc_name", "medicine_name"], as_index=False)["extra_weekly_units"]
        .sum()
    )
    demand_df["extra_daily_units"] = np.round(demand_df["extra_weekly_units"] / 7.0, 1)
    demand_df["extra_4w_units"] = demand_df["extra_weekly_units"] * 4
    return demand_df.sort_values("extra_weekly_units", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    artifact = load_model_artifact()
    print("=== Model Loaded ===")
    print(f"Metrics: {artifact['metrics']}")

    print("\n--- 1. Latest Baseline Forecast (Top 6) ---")
    base_fc = predict_outbreaks(mode="latest", model_artifact=artifact)
    print(
        base_fc[["phc_name", "disease", "prev_week_cases", "predicted_cases", "risk_level"]]
        .head(6)
        .to_string(index=False)
    )
    print("Risk counts:", base_fc["risk_level"].value_counts().to_dict())

    print("\n--- 2. Monsoon Peak + Surge Forecast (Top 8) ---")
    monsoon_fc = predict_outbreaks(
        mode="monsoon_peak",
        rainfall_boost=20.0,
        humidity_boost=5.0,
        opd_mult=1.2,
        model_artifact=artifact,
    )
    print(
        monsoon_fc[
            ["phc_name", "disease", "prev_week_cases", "predicted_cases", "change_pct", "risk_level"]
        ]
        .head(8)
        .to_string(index=False)
    )
    print("Risk counts:", monsoon_fc["risk_level"].value_counts().to_dict())

    print("\n--- 3. Extra Medicine Demand Under Monsoon Surge (Top 8) ---")
    med_demand = estimate_medicine_demand(monsoon_fc)
    print(
        med_demand[["phc_name", "medicine_name", "extra_weekly_units", "extra_daily_units"]]
        .head(8)
        .to_string(index=False)
    )
