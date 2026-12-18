from pathlib import Path
import numpy as np
import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from forecast import (
    estimate_medicine_demand,
    load_model_artifact,
    load_reference_data,
    predict_outbreaks,
)
from inventory import analyze_inventory, compute_inventory_kpis
from redistribute import build_milk_run_routes, compute_transfer_kpis, optimize_redistribution

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"

# Load trained model and reference datasets once at startup
ARTIFACT = load_model_artifact()
PHC_DF, HIST_DF = load_reference_data()


def clean_records(df: pd.DataFrame) -> list:
    if df is None or len(df) == 0:
        return []
    cleaned = df.replace([np.inf, -np.inf], np.nan)
    records = []
    for row in cleaned.to_dict(orient="records"):
        out = {}
        for k, v in row.items():
            if pd.isna(v):
                out[k] = None
            elif isinstance(v, (np.integer,)):
                out[k] = int(v)
            elif isinstance(v, (np.floating,)):
                out[k] = float(v)
            elif isinstance(v, (np.bool_,)):
                out[k] = bool(v)
            else:
                out[k] = v
        records.append(out)
    return records


def to_float(val, default, lo, hi):
    try:
        x = float(val)
        return max(lo, min(hi, x))
    except (TypeError, ValueError):
        return default


def to_int(val, default, lo, hi):
    try:
        x = int(float(val))
        return max(lo, min(hi, x))
    except (TypeError, ValueError):
        return default


async def index(request: Request):
    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    return HTMLResponse(html)


async def simulate(request: Request):
    q = request.query_params
    mode = q.get("mode", "monsoon_peak")
    if mode not in ("latest", "monsoon_peak"):
        mode = "monsoon_peak"

    rainfall_boost = to_float(q.get("rainfall_boost"), 20.0, 0.0, 80.0)
    humidity_boost = to_float(q.get("humidity_boost"), 5.0, 0.0, 25.0)
    opd_mult = to_float(q.get("opd_mult"), 1.2, 0.8, 2.0)
    fest_raw = q.get("festival_flag", "auto")
    festival_flag = 1 if fest_raw == "1" else (0 if fest_raw == "0" else None)

    coverage_days = to_int(q.get("coverage_days"), 21, 14, 35)
    max_distance_km = to_float(q.get("max_distance_km"), 120.0, 40.0, 150.0)
    min_transfer_units = to_int(q.get("min_transfer_units"), 20, 10, 100)

    forecast_df = predict_outbreaks(
        mode=mode,
        rainfall_boost=rainfall_boost,
        humidity_boost=humidity_boost,
        opd_mult=opd_mult,
        festival_flag=festival_flag,
        model_artifact=ARTIFACT,
        phc_df=PHC_DF,
        hist_df=HIST_DF,
    )
    demand_df = estimate_medicine_demand(forecast_df)
    batch_df, summary_df = analyze_inventory(
        demand_df=demand_df,
        coverage_days=coverage_days,
    )
    inv_kpis = compute_inventory_kpis(batch_df, summary_df)
    transfers_df = optimize_redistribution(
        batch_df,
        summary_df,
        max_distance_km=max_distance_km,
        min_transfer_units=min_transfer_units,
        donor_reserve_days=coverage_days,
    )
    tr_kpis = compute_transfer_kpis(transfers_df, inv_kpis)
    milk_runs_df = build_milk_run_routes(transfers_df)

    high_risk_alerts = int((forecast_df["risk_level"] == "High").sum())
    imp_df = (
        pd.DataFrame({
            "feature": ARTIFACT["features"],
            "importance_pct": np.round(ARTIFACT["model"].feature_importances_ * 100.0, 2),
        })
        .sort_values("importance_pct", ascending=False)
        .head(10)
    )

    medicines = sorted(summary_df["medicine_name"].unique().tolist())
    phc_names = sorted(PHC_DF["phc_name"].unique().tolist())

    return JSONResponse({
        "meta": {
            "mode": mode,
            "high_risk_alerts": high_risk_alerts,
            "model_metrics": ARTIFACT["metrics"],
            "medicines": medicines,
            "phc_names": phc_names,
        },
        "inv_kpis": inv_kpis,
        "tr_kpis": tr_kpis,
        "phcs": clean_records(PHC_DF),
        "forecasts": clean_records(forecast_df),
        "demands": clean_records(demand_df),
        "batches": clean_records(batch_df.sort_values("days_to_expiry")),
        "summaries": clean_records(summary_df),
        "transfers": clean_records(transfers_df),
        "milk_runs": clean_records(milk_runs_df),
        "feature_importances": clean_records(imp_df),
    })


app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/simulate", simulate),
    ]
)

if __name__ == "__main__":
    print("\n  Jaipur PHC AI Dashboard live -> http://127.0.0.1:8000\n")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
