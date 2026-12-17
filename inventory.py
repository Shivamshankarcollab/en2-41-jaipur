import numpy as np
import pandas as pd

INVENTORY_PATH = "data/medicine_inventory.csv"
PHC_PATH = "data/phc_master.csv"


def analyze_inventory(
    demand_df=None,
    inventory_path=INVENTORY_PATH,
    phc_path=PHC_PATH,
    coverage_days=21,
    watch_days=60,
    as_of_date=None,
):
    inv_df = pd.read_csv(inventory_path)
    phc_df = pd.read_csv(phc_path)

    df = inv_df.merge(
        phc_df[["phc_id", "phc_name", "lat", "lon"]],
        on="phc_id",
        how="left",
    )

    if demand_df is not None and len(demand_df) > 0:
        d_sub = demand_df[["phc_id", "medicine_name", "extra_daily_units"]].copy()
        df = df.merge(d_sub, on=["phc_id", "medicine_name"], how="left")
        df["extra_daily_units"] = df["extra_daily_units"].fillna(0.0).astype(float)
    else:
        df["extra_daily_units"] = 0.0

    df["daily_baseline_usage"] = df["daily_baseline_usage"].astype(float)
    df["effective_daily_usage"] = df["daily_baseline_usage"] + df["extra_daily_units"]
    df["unit_cost_inr"] = df["unit_cost_inr"].astype(float)
    df["quantity_available"] = df["quantity_available"].astype(int)

    today = (
        pd.Timestamp(as_of_date).normalize()
        if as_of_date is not None
        else pd.Timestamp.now().normalize()
    )
    df["expiry_dt"] = pd.to_datetime(df["expiry_date"]).dt.normalize()
    df["days_to_expiry"] = (df["expiry_dt"] - today).dt.days.astype(int)

    # Sort strictly in FEFO order (earliest expiry first within each PHC + medicine)
    df = df.sort_values(
        ["phc_id", "medicine_name", "expiry_dt", "batch_id"]
    ).reset_index(drop=True)

    batch_records = []
    for (_, _), grp in df.groupby(["phc_id", "medicine_name"], sort=False):
        prior_consumed = 0.0
        rank = 1
        for rec in grp.to_dict("records"):
            qty = int(rec["quantity_available"])
            dte = int(rec["days_to_expiry"])
            rate = float(rec["effective_daily_usage"])
            cost = float(rec["unit_cost_inr"])

            if dte <= 0:
                consumable = 0
                at_risk = qty
                b_status = "EXPIRED"
            else:
                start_day = (prior_consumed / rate) if rate > 0 else 9999.0
                window_days = max(0.0, dte - start_day)
                consumable = min(qty, int(np.floor(window_days * rate))) if rate > 0 else 0
                at_risk = max(0, qty - consumable)
                prior_consumed += consumable

                if at_risk > 0:
                    b_status = "AT_RISK"
                elif dte <= watch_days:
                    b_status = "NEAR_EXPIRY_WATCH"
                else:
                    b_status = "HEALTHY"

            batch_records.append({
                "batch_id": rec["batch_id"],
                "phc_id": rec["phc_id"],
                "phc_name": rec["phc_name"],
                "lat": rec["lat"],
                "lon": rec["lon"],
                "medicine_name": rec["medicine_name"],
                "fefo_rank": rank,
                "quantity_available": qty,
                "expiry_date": rec["expiry_dt"].strftime("%Y-%m-%d"),
                "days_to_expiry": dte,
                "unit_cost_inr": cost,
                "daily_baseline_usage": round(rec["daily_baseline_usage"], 1),
                "extra_daily_units": round(rec["extra_daily_units"], 1),
                "effective_daily_usage": round(rate, 1),
                "consumable_before_expiry": consumable,
                "at_risk_units": at_risk,
                "at_risk_value_inr": round(at_risk * cost, 2),
                "batch_status": b_status,
            })
            rank += 1

    batch_df = pd.DataFrame(batch_records)

    summary_records = []
    for (phc_id, phc_name, lat, lon, med_name), grp in batch_df.groupby(
        ["phc_id", "phc_name", "lat", "lon", "medicine_name"], sort=False
    ):
        non_exp = grp[grp["days_to_expiry"] > 0]
        total_stock = int(non_exp["quantity_available"].sum())
        usable_stock = int(non_exp["consumable_before_expiry"].sum())
        at_risk_units = int(grp["at_risk_units"].sum())
        at_risk_value = round(float(grp["at_risk_value_inr"].sum()), 2)

        base_rate = float(grp["daily_baseline_usage"].iloc[0])
        extra_rate = float(grp["extra_daily_units"].iloc[0])
        eff_rate = float(grp["effective_daily_usage"].iloc[0])

        days_of_stock = round(usable_stock / eff_rate, 1) if eff_rate > 0 else 999.0
        earliest_dte = int(non_exp["days_to_expiry"].min()) if len(non_exp) > 0 else 0
        shortage_units = max(0, int(np.ceil((coverage_days * eff_rate) - usable_stock)))

        if days_of_stock < 10:
            s_status = "CRITICAL_LOW"
        elif days_of_stock < 18:
            s_status = "LOW_STOCK"
        elif at_risk_units > 0:
            s_status = "SURPLUS_AT_RISK"
        else:
            s_status = "HEALTHY"

        summary_records.append({
            "phc_id": phc_id,
            "phc_name": phc_name,
            "lat": lat,
            "lon": lon,
            "medicine_name": med_name,
            "num_batches": int(len(grp)),
            "total_stock": total_stock,
            "usable_stock": usable_stock,
            "at_risk_units": at_risk_units,
            "at_risk_value_inr": at_risk_value,
            "daily_baseline_usage": round(base_rate, 1),
            "extra_daily_units": round(extra_rate, 1),
            "effective_daily_usage": round(eff_rate, 1),
            "days_of_stock": days_of_stock,
            "earliest_expiry_days": earliest_dte,
            "shortage_units": shortage_units,
            "stock_status": s_status,
        })

    summary_df = pd.DataFrame(summary_records)
    return batch_df, summary_df


def compute_inventory_kpis(batch_df, summary_df):
    return {
        "total_batches": int(len(batch_df)),
        "at_risk_batches": int((batch_df["at_risk_units"] > 0).sum()),
        "total_at_risk_units": int(batch_df["at_risk_units"].sum()),
        "total_at_risk_value_inr": round(float(batch_df["at_risk_value_inr"].sum()), 2),
        "critical_low_items": int((summary_df["stock_status"] == "CRITICAL_LOW").sum()),
        "low_stock_items": int((summary_df["stock_status"] == "LOW_STOCK").sum()),
        "total_shortage_units": int(summary_df["shortage_units"].sum()),
    }


if __name__ == "__main__":
    from forecast import estimate_medicine_demand, load_model_artifact, predict_outbreaks

    artifact = load_model_artifact()

    print("=== 1. INVENTORY ANALYSIS (Latest Baseline Demand) ===")
    base_fc = predict_outbreaks(mode="latest", model_artifact=artifact)
    base_demand = estimate_medicine_demand(base_fc)
    b_base, s_base = analyze_inventory(demand_df=base_demand)
    print("KPIs:", compute_inventory_kpis(b_base, s_base))

    print("\nTop 8 At-Risk Batches (FEFO):")
    cols_b = ["batch_id", "phc_name", "medicine_name", "days_to_expiry", "quantity_available", "at_risk_units", "at_risk_value_inr"]
    print(b_base.sort_values("at_risk_value_inr", ascending=False)[cols_b].head(8).to_string(index=False))

    print("\n=== 2. INVENTORY ANALYSIS (Monsoon Peak + Surge Demand) ===")
    mon_fc = predict_outbreaks(
        mode="monsoon_peak", rainfall_boost=20.0, humidity_boost=5.0, opd_mult=1.2, model_artifact=artifact
    )
    mon_demand = estimate_medicine_demand(mon_fc)
    b_mon, s_mon = analyze_inventory(demand_df=mon_demand)
    print("KPIs:", compute_inventory_kpis(b_mon, s_mon))

    print("\nTop 8 At-Risk Batches Under Monsoon Surge:")
    print(b_mon.sort_values("at_risk_value_inr", ascending=False)[cols_b].head(8).to_string(index=False))

    print("\nTop 10 Shortage / Low-Stock PHC Items Under Monsoon Surge:")
    cols_s = ["phc_name", "medicine_name", "usable_stock", "effective_daily_usage", "days_of_stock", "shortage_units", "stock_status"]
    print(s_mon.sort_values("days_of_stock")[cols_s].head(10).to_string(index=False))
