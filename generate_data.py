import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

os.makedirs("data", exist_ok=True)
np.random.seed(42)

# 1. phc_master.csv (12 Jaipur district PHCs/blocks with approximate coordinates)
phcs = [
    ("JPR_01", "PHC Sanganer", 26.8190, 75.7860, 5200, 0.72),
    ("JPR_02", "PHC Bassi", 26.8350, 76.0460, 1400, 0.45),
    ("JPR_03", "PHC Chomu", 27.1650, 75.7200, 2100, 0.50),
    ("JPR_04", "PHC Amber", 26.9855, 75.8513, 2800, 0.60),
    ("JPR_05", "PHC Shahpura", 27.3860, 75.9590, 1200, 0.40),
    ("JPR_06", "PHC Bagru", 26.8130, 75.5480, 1600, 0.55),
    ("JPR_07", "PHC Chaksu", 26.6030, 75.9530, 1100, 0.48),
    ("JPR_08", "PHC Phagi", 26.5780, 75.5730, 800, 0.35),
    ("JPR_09", "PHC Dudu", 26.6830, 75.2340, 950, 0.38),
    ("JPR_10", "PHC Jamwa Ramgarh", 27.0430, 76.0590, 700, 0.42),
    ("JPR_11", "PHC Kotputli", 27.7050, 76.1990, 1800, 0.52),
    ("JPR_12", "PHC Viratnagar", 27.4240, 76.1780, 850, 0.44),
]
phc_df = pd.DataFrame(
    phcs,
    columns=["phc_id", "phc_name", "lat", "lon", "population_density", "sanitation_waterlog_score"]
)
phc_df.to_csv("data/phc_master.csv", index=False)

# 2. medicine_inventory.csv (Batch-wise stock with near-expiry batches for FEFO demo)
medicines = [
    ("Paracetamol 500mg", 2.0, 120),
    ("ORS Packet", 15.0, 60),
    ("Artesunate (Antimalarial)", 45.0, 25),
    ("Azithromycin 500mg", 18.0, 40),
    ("IV Fluid NS 500ml", 35.0, 30),
]

today = datetime.now().date()
inv_rows = []
batch_no = 1001

for _, row in phc_df.iterrows():
    phc_id = row["phc_id"]
    for med_name, cost, base_usage in medicines:
        if phc_id in ["JPR_01", "JPR_04"] and med_name in ["Paracetamol 500mg", "ORS Packet", "Artesunate (Antimalarial)"]:
            qty_main = int(base_usage * np.random.randint(6, 12))
            dte_main = int(np.random.randint(150, 300))
        else:
            qty_main = int(base_usage * np.random.randint(20, 42))
            dte_main = int(np.random.randint(160, 365))

        inv_rows.append({
            "batch_id": f"B{batch_no}",
            "phc_id": phc_id,
            "medicine_name": med_name,
            "quantity_available": qty_main,
            "expiry_date": (today + timedelta(days=dte_main)).strftime("%Y-%m-%d"),
            "unit_cost_inr": cost,
            "daily_baseline_usage": base_usage
        })
        batch_no += 1

        if phc_id in ["JPR_02", "JPR_03", "JPR_05", "JPR_06", "JPR_07", "JPR_11"] and np.random.rand() < 0.7:
            dte_old = int(np.random.randint(22, 52))
            qty_old = int(base_usage * np.random.randint(45, 75))
            inv_rows.append({
                "batch_id": f"B{batch_no}",
                "phc_id": phc_id,
                "medicine_name": med_name,
                "quantity_available": qty_old,
                "expiry_date": (today + timedelta(days=dte_old)).strftime("%Y-%m-%d"),
                "unit_cost_inr": cost,
                "daily_baseline_usage": base_usage
            })
            batch_no += 1

inv_df = pd.DataFrame(inv_rows)
inv_df.to_csv("data/medicine_inventory.csv", index=False)

# 3. outbreak_history.csv (104 weeks of synthetic Jaipur seasonal data with 10 features)
diseases = ["Dengue", "Malaria", "Viral Fever"]
start_date = datetime(2024, 12, 16).date()
outbreak_rows = []

for _, phc in phc_df.iterrows():
    pop_scale = 0.7 + 0.3 * (phc["population_density"] / 2000.0)
    san = phc["sanitation_waterlog_score"]

    for disease in diseases:
        prev_1w = 2 if disease != "Viral Fever" else 14
        prev_2w = 2 if disease != "Viral Fever" else 12

        for w in range(104):
            week_date = start_date + timedelta(weeks=w)
            month = week_date.month

            if month in [7, 8, 9]:
                rain = np.random.uniform(45, 125)
                humidity = np.random.uniform(68, 90)
                temp = np.random.uniform(28, 34)
            elif month == 10:
                rain = np.random.uniform(5, 28)
                humidity = np.random.uniform(50, 70)
                temp = np.random.uniform(26, 33)
            elif month in [4, 5, 6]:
                rain = np.random.uniform(0, 14)
                humidity = np.random.uniform(22, 42)
                temp = np.random.uniform(36, 43)
            else:
                rain = np.random.uniform(0, 8)
                humidity = np.random.uniform(38, 58)
                temp = np.random.uniform(14, 26)

            festival = 1 if month in [10, 11, 3] else 0
            neighbor_cases = max(0, int(prev_1w * np.random.uniform(0.75, 1.3)))
            wet_factor = rain * (0.6 + san)

            if disease == "Viral Fever":
                winter_boost = 7.0 if month in [11, 12, 1] else 0.0
                expected = (
                    (7.0 + winter_boost + 0.14 * wet_factor + 2.5 * festival) * pop_scale
                    + 0.28 * prev_1w + 0.10 * prev_2w + 0.12 * neighbor_cases
                )
            elif disease == "Dengue":
                post_monsoon = 5.0 if month == 10 else 0.0
                expected = (
                    (0.6 + post_monsoon + 0.20 * wet_factor + 2.2 * festival) * pop_scale
                    + 0.28 * prev_1w + 0.10 * prev_2w + 0.12 * neighbor_cases
                )
            else:  # Malaria
                expected = (
                    (0.5 + 0.16 * wet_factor + 1.5 * festival) * pop_scale
                    + 0.26 * prev_1w + 0.10 * prev_2w + 0.12 * neighbor_cases
                )

            target = max(0, int(round(expected + np.random.normal(0, max(1.5, 0.12 * expected)))))
            opd_fever = int(max(12, prev_1w * 3.8 + 0.35 * wet_factor + np.random.uniform(18, 65)))

            outbreak_rows.append({
                "week_start": week_date.strftime("%Y-%m-%d"),
                "phc_id": phc["phc_id"],
                "disease": disease,
                "rainfall_lag_2w": round(rain, 1),
                "avg_temp_c": round(temp, 1),
                "humidity_pct": round(humidity, 1),
                "cases_lag_1w": prev_1w,
                "cases_lag_2w": prev_2w,
                "opd_fever_footfall": opd_fever,
                "neighbor_cases_lag_1w": neighbor_cases,
                "population_density": phc["population_density"],
                "sanitation_waterlog_score": san,
                "festival_or_migration_flag": festival,
                "target_cases": target
            })
            prev_2w = prev_1w
            prev_1w = target

out_df = pd.DataFrame(outbreak_rows)
out_df.to_csv("data/outbreak_history.csv", index=False)

print("Done! Generated:")
print(f" - data/phc_master.csv ({len(phc_df)} rows)")
print(f" - data/medicine_inventory.csv ({len(inv_df)} rows)")
print(f" - data/outbreak_history.csv ({len(out_df)} rows)")
