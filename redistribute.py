import numpy as np
import pandas as pd


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two GPS points in km (vectorized-safe)."""
    r = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def estimate_transport_cost(dist_km):
    """Approx road distance (1.25x straight-line) utility-van transport cost in INR."""
    road_km = dist_km * 1.25
    return round(road_km, 1), round(120.0 + road_km * 10.0, 2)


def max_safe_incoming_qty(r_schedule, r_rate, batch_dte, transit_days):
    """
    Max incoming units receiver can absorb BEFORE expiry without causing
    cascading expiry of receiver's own later-expiring batches (FEFO check).
    """
    if r_rate <= 0:
        return 0
    usable_window = int(batch_dte) - int(transit_days)
    if usable_window <= 0:
        return 0

    qty_before = sum(q for (ed, q) in r_schedule if ed <= batch_dte)
    cap = int(np.floor(usable_window * r_rate)) - qty_before
    if cap <= 0:
        return 0

    sorted_sched = sorted(r_schedule + [(int(batch_dte), 0)], key=lambda x: x[0])
    cum = 0
    for ed, q in sorted_sched:
        cum += q
        if ed > batch_dte:
            slack = int(np.floor(ed * r_rate)) - cum
            cap = min(cap, slack)
            if cap <= 0:
                return 0
    return max(0, cap)


def compute_urgency_score(days_of_stock, shortage_units):
    dos_score = np.clip((21.0 - days_of_stock) / 21.0, 0.0, 1.0) * 70.0
    short_bonus = 30.0 if shortage_units > 0 else 0.0
    return round(float(dos_score + short_bonus), 1)


def optimize_redistribution(
    batch_df,
    summary_df,
    max_distance_km=120.0,
    min_transfer_units=20,
    donor_reserve_days=21,
):
    # Track receiver FEFO schedules (only non-expired stock)
    recv_schedule = {}
    for _, row in batch_df[batch_df["days_to_expiry"] > 0].iterrows():
        key = (row["phc_id"], row["medicine_name"])
        recv_schedule.setdefault(key, []).append(
            (int(row["days_to_expiry"]), int(row["quantity_available"]))
        )

    summary_map = {}
    for _, row in summary_df.iterrows():
        key = (row["phc_id"], row["medicine_name"])
        summary_map[key] = row.to_dict()

    recv_shortage = {k: int(v["shortage_units"]) for k, v in summary_map.items()}
    donor_avail = {
        row["batch_id"]: int(row["at_risk_units"])
        for _, row in batch_df.iterrows()
        if row["at_risk_units"] > 0 and row["days_to_expiry"] > 2
    }

    # Track already-reserved healthy units from each PHC+medicine for Pass 2
    healthy_used = {k: 0 for k in summary_map}
    transfers = []
    tid = 1

    # ------------------------------------------------------------------
    # PASS 1: EXPIRY_RESCUE (move near-expiry at-risk units first)
    # ------------------------------------------------------------------
    risk_batches = batch_df[
        (batch_df["at_risk_units"] > 0) & (batch_df["days_to_expiry"] > 2)
    ].sort_values(["days_to_expiry", "at_risk_value_inr"], ascending=[True, False])

    for _, d_batch in risk_batches.iterrows():
        b_id = d_batch["batch_id"]
        d_phc = d_batch["phc_id"]
        med = d_batch["medicine_name"]
        dte = int(d_batch["days_to_expiry"])
        cost = float(d_batch["unit_cost_inr"])

        # Phase 1A = shortage PHCs first; Phase 1B = safe absorber PHCs
        for only_shortage in (True, False):
            if donor_avail.get(b_id, 0) < min_transfer_units:
                break

            candidates = []
            for (r_phc, r_med), r_info in summary_map.items():
                if r_med != med or r_phc == d_phc:
                    continue
                if r_info["at_risk_units"] > 0:
                    continue  # skip PHCs already facing expiry waste on this medicine

                rem_short = recv_shortage.get((r_phc, med), 0)
                if only_shortage and rem_short <= 0:
                    continue
                if (not only_shortage) and rem_short > 0:
                    continue

                dist_km = haversine_km(
                    d_batch["lat"], d_batch["lon"], r_info["lat"], r_info["lon"]
                )
                if dist_km > max_distance_km:
                    continue

                transit_days = 1 if dist_km <= 80.0 else 2
                safe_cap = max_safe_incoming_qty(
                    recv_schedule.get((r_phc, med), []),
                    float(r_info["effective_daily_usage"]),
                    dte,
                    transit_days,
                )
                if safe_cap < min_transfer_units:
                    continue

                urgency = compute_urgency_score(r_info["days_of_stock"], rem_short)
                prox_score = 100.0 / (1.0 + dist_km / 30.0)
                exp_score = np.clip((60.0 - dte) / 60.0, 0.0, 1.0) * 100.0
                priority = round(float(0.45 * urgency + 0.30 * prox_score + 0.25 * exp_score), 1)

                candidates.append({
                    "r_phc": r_phc,
                    "r_info": r_info,
                    "dist_km": dist_km,
                    "transit_days": transit_days,
                    "rem_short": rem_short,
                    "safe_cap": safe_cap,
                    "urgency": urgency,
                    "priority": priority,
                })

            candidates.sort(key=lambda x: x["priority"], reverse=True)

            for cand in candidates:
                avail = donor_avail.get(b_id, 0)
                if avail < min_transfer_units:
                    break

                r_phc = cand["r_phc"]
                r_key = (r_phc, med)
                # Recompute safe_cap in case earlier iteration changed schedule
                safe_cap = max_safe_incoming_qty(
                    recv_schedule.get(r_key, []),
                    float(cand["r_info"]["effective_daily_usage"]),
                    dte,
                    cand["transit_days"],
                )
                if only_shortage:
                    qty = min(avail, recv_shortage[r_key], safe_cap)
                else:
                    qty = min(avail, safe_cap)

                if qty < min_transfer_units:
                    continue

                road_km, trans_cost = estimate_transport_cost(cand["dist_km"])
                val_saved = round(qty * cost, 2)
                net_savings = round(val_saved - trans_cost, 2)
                if net_savings <= 0:
                    continue

                short_covered = min(qty, recv_shortage[r_key])
                donor_avail[b_id] -= qty
                recv_shortage[r_key] = max(0, recv_shortage[r_key] - short_covered)
                recv_schedule.setdefault(r_key, []).append((dte, int(qty)))

                transfers.append({
                    "transfer_id": f"TR_{tid:03d}",
                    "transfer_type": "EXPIRY_RESCUE",
                    "batch_id": b_id,
                    "medicine_name": med,
                    "from_phc_id": d_phc,
                    "from_phc": d_batch["phc_name"],
                    "from_lat": float(d_batch["lat"]),
                    "from_lon": float(d_batch["lon"]),
                    "to_phc_id": r_phc,
                    "to_phc": cand["r_info"]["phc_name"],
                    "to_lat": float(cand["r_info"]["lat"]),
                    "to_lon": float(cand["r_info"]["lon"]),
                    "quantity_moved": int(qty),
                    "shortage_covered": int(short_covered),
                    "days_to_expiry": dte,
                    "distance_km": round(cand["dist_km"], 1),
                    "est_road_km": road_km,
                    "transit_days": cand["transit_days"],
                    "value_saved_inr": val_saved,
                    "est_transport_inr": trans_cost,
                    "net_savings_inr": net_savings,
                    "urgency_score": cand["urgency"],
                    "priority_score": cand["priority"],
                    "to_days_of_stock": float(cand["r_info"]["days_of_stock"]),
                    "reason": (
                        f"Near-expiry ({dte}d) batch -> covers {short_covered} shortage"
                        if short_covered > 0
                        else f"Near-expiry ({dte}d) rescue -> safe absorption before expiry"
                    ),
                })
                tid += 1

    # ------------------------------------------------------------------
    # PASS 2: STOCKOUT_RELIEF (healthy surplus > reserve days -> shortages)
    # ------------------------------------------------------------------
    shortage_items = [
        (k, info)
        for k, info in summary_map.items()
        if recv_shortage.get(k, 0) >= min_transfer_units
    ]
    shortage_items.sort(key=lambda item: (item[1]["days_of_stock"], -recv_shortage[item[0]]))

    for (r_phc, med), r_info in shortage_items:
        # Collect candidate healthy donor PHCs for same medicine
        donors = []
        for (d_phc, d_med), d_info in summary_map.items():
            if d_med != med or d_phc == r_phc:
                continue
            reserve = int(np.ceil(float(d_info["effective_daily_usage"]) * donor_reserve_days))
            # Only healthy stock (excluding remaining at-risk units) counts as transferable surplus
            surplus = int(d_info["usable_stock"]) - reserve - healthy_used[(d_phc, med)]
            if surplus < min_transfer_units:
                continue

            dist_km = haversine_km(d_info["lat"], d_info["lon"], r_info["lat"], r_info["lon"])
            if dist_km > max_distance_km:
                continue

            # Pick longest-shelf-life batch id for labelling
            d_batches = batch_df[
                (batch_df["phc_id"] == d_phc)
                & (batch_df["medicine_name"] == med)
                & (batch_df["days_to_expiry"] > donor_reserve_days)
            ].sort_values("days_to_expiry", ascending=False)
            if len(d_batches) == 0:
                continue

            donors.append({
                "d_phc": d_phc,
                "d_info": d_info,
                "batch_id": str(d_batches.iloc[0]["batch_id"]),
                "dte": int(d_batches.iloc[0]["days_to_expiry"]),
                "cost": float(d_batches.iloc[0]["unit_cost_inr"]),
                "surplus": surplus,
                "dist_km": dist_km,
            })

        donors.sort(key=lambda x: x["dist_km"])

        for d in donors:
            rem_short = recv_shortage[(r_phc, med)]
            if rem_short < min_transfer_units:
                break

            d_key = (d["d_phc"], med)
            reserve = int(np.ceil(float(d["d_info"]["effective_daily_usage"]) * donor_reserve_days))
            avail_surplus = int(d["d_info"]["usable_stock"]) - reserve - healthy_used[d_key]
            qty = min(rem_short, avail_surplus)
            if qty < min_transfer_units:
                continue

            road_km, trans_cost = estimate_transport_cost(d["dist_km"])
            transit_days = 1 if d["dist_km"] <= 80.0 else 2
            urgency = compute_urgency_score(r_info["days_of_stock"], rem_short)
            prox_score = 100.0 / (1.0 + d["dist_km"] / 30.0)
            priority = round(float(0.60 * urgency + 0.40 * prox_score), 1)

            healthy_used[d_key] += qty
            recv_shortage[(r_phc, med)] -= qty
            recv_schedule.setdefault((r_phc, med), []).append((d["dte"], int(qty)))

            transfers.append({
                "transfer_id": f"TR_{tid:03d}",
                "transfer_type": "STOCKOUT_RELIEF",
                "batch_id": d["batch_id"],
                "medicine_name": med,
                "from_phc_id": d["d_phc"],
                "from_phc": d["d_info"]["phc_name"],
                "from_lat": float(d["d_info"]["lat"]),
                "from_lon": float(d["d_info"]["lon"]),
                "to_phc_id": r_phc,
                "to_phc": r_info["phc_name"],
                "to_lat": float(r_info["lat"]),
                "to_lon": float(r_info["lon"]),
                "quantity_moved": int(qty),
                "shortage_covered": int(qty),
                "days_to_expiry": d["dte"],
                "distance_km": round(d["dist_km"], 1),
                "est_road_km": road_km,
                "transit_days": transit_days,
                "value_saved_inr": 0.0,  # Healthy stock: prevents stockout, not expiry waste
                "est_transport_inr": trans_cost,
                "net_savings_inr": round(-trans_cost, 2),
                "urgency_score": urgency,
                "priority_score": priority,
                "to_days_of_stock": float(r_info["days_of_stock"]),
                "reason": f"Safe surplus (> {donor_reserve_days}d buffer) -> relieves {r_info['days_of_stock']}d stockout risk",
            })
            tid += 1

    cols = [
        "transfer_id", "transfer_type", "batch_id", "medicine_name",
        "from_phc_id", "from_phc", "from_lat", "from_lon",
        "to_phc_id", "to_phc", "to_lat", "to_lon",
        "quantity_moved", "shortage_covered", "days_to_expiry",
        "distance_km", "est_road_km", "transit_days",
        "value_saved_inr", "est_transport_inr", "net_savings_inr",
        "urgency_score", "priority_score", "to_days_of_stock", "reason",
    ]
    if not transfers:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(transfers).sort_values(
        ["transfer_type", "priority_score"], ascending=[True, False]
    ).reset_index(drop=True)


def compute_transfer_kpis(transfers_df, inv_kpis):
    if transfers_df is None or len(transfers_df) == 0:
        return {
            "total_transfers": 0,
            "expiry_rescue_transfers": 0,
            "stockout_relief_transfers": 0,
            "total_units_moved": 0,
            "expiry_rescue_units": 0,
            "gross_value_saved_inr": 0.0,
            "rescue_transport_inr": 0.0,
            "net_expiry_savings_inr": 0.0,
            "total_transport_cost_inr": 0.0,
            "waste_reduction_pct": 0.0,
            "shortage_units_filled": 0,
            "shortage_coverage_pct": 0.0,
        }

    rescue = transfers_df[transfers_df["transfer_type"] == "EXPIRY_RESCUE"]
    relief = transfers_df[transfers_df["transfer_type"] == "STOCKOUT_RELIEF"]

    gross_saved = float(rescue["value_saved_inr"].sum())
    rescue_trans = float(rescue["est_transport_inr"].sum())
    total_trans = float(transfers_df["est_transport_inr"].sum())
    short_filled = int(transfers_df["shortage_covered"].sum())

    at_risk_val = float(inv_kpis.get("total_at_risk_value_inr", 0.0))
    total_short = float(inv_kpis.get("total_shortage_units", 0.0))

    return {
        "total_transfers": int(len(transfers_df)),
        "expiry_rescue_transfers": int(len(rescue)),
        "stockout_relief_transfers": int(len(relief)),
        "total_units_moved": int(transfers_df["quantity_moved"].sum()),
        "expiry_rescue_units": int(rescue["quantity_moved"].sum()),
        "gross_value_saved_inr": round(gross_saved, 2),
        "rescue_transport_inr": round(rescue_trans, 2),
        "net_expiry_savings_inr": round(gross_saved - rescue_trans, 2),
        "total_transport_cost_inr": round(total_trans, 2),
        "waste_reduction_pct": round((gross_saved / at_risk_val * 100.0), 1) if at_risk_val > 0 else 0.0,
        "shortage_units_filled": short_filled,
        "shortage_coverage_pct": round((short_filled / total_short * 100.0), 1) if total_short > 0 else 0.0,
    }



def build_milk_run_routes(transfers_df, max_stops=3, max_detour_km=60.0):
    """
    Multiple donor PHCs se ek hi receiver PHC jaane wale transfers ko
    single consolidated van (Milk-Run) me club karta hai.
    """
    if transfers_df is None or len(transfers_df) == 0:
        return pd.DataFrame()

    routes = []
    route_no = 1

    for to_id, grp in transfers_df.groupby("to_phc_id", sort=False):
        to_name = grp["to_phc"].iloc[0]
        to_lat = float(grp["to_lat"].iloc[0])
        to_lon = float(grp["to_lon"].iloc[0])

        donors = {}
        for _, r in grp.iterrows():
            fid = r["from_phc_id"]
            if fid not in donors:
                donors[fid] = {
                    "phc_id": fid,
                    "phc_name": r["from_phc"],
                    "lat": float(r["from_lat"]),
                    "lon": float(r["from_lon"]),
                    "units": 0,
                    "separate_cost": 0.0,
                    "batches": [],
                }
            donors[fid]["units"] += int(r["quantity_moved"])
            donors[fid]["separate_cost"] += float(r["est_transport_inr"])
            donors[fid]["batches"].append(
                f"{r['batch_id']} ({r['medicine_name']}: {int(r['quantity_moved'])})"
            )

        unvisited = list(donors.values())
        unvisited.sort(
            key=lambda d: haversine_km(d["lat"], d["lon"], to_lat, to_lon),
            reverse=True,
        )

        while unvisited:
            current = unvisited.pop(0)
            stops = [current]
            total_straight_km = 0.0

            while len(stops) < max_stops and unvisited:
                last = stops[-1]
                best_idx = min(
                    range(len(unvisited)),
                    key=lambda i: haversine_km(
                        last["lat"], last["lon"], unvisited[i]["lat"], unvisited[i]["lon"]
                    ),
                )
                hop_km = haversine_km(
                    last["lat"], last["lon"], unvisited[best_idx]["lat"], unvisited[best_idx]["lon"]
                )
                if hop_km <= max_detour_km:
                    total_straight_km += hop_km
                    stops.append(unvisited.pop(best_idx))
                else:
                    break

            total_straight_km += haversine_km(
                stops[-1]["lat"], stops[-1]["lon"], to_lat, to_lon
            )

            road_km, clubbed_cost = estimate_transport_cost(total_straight_km)
            separate_cost = round(sum(s["separate_cost"] for s in stops), 2)
            transport_saved = round(max(0.0, separate_cost - clubbed_cost), 2)

            route_path = " -> ".join([s["phc_name"] for s in stops] + [to_name])
            manifest = "; ".join(b for s in stops for b in s["batches"])

            routes.append({
                "route_id": f"VAN_{route_no:02d}",
                "pickup_stops": len(stops),
                "route_path": route_path,
                "to_phc": to_name,
                "total_units": sum(s["units"] for s in stops),
                "est_road_km": road_km,
                "separate_trips_cost_inr": separate_cost,
                "clubbed_van_cost_inr": clubbed_cost,
                "transport_saved_inr": transport_saved,
                "batch_manifest": manifest,
            })
            route_no += 1

    return pd.DataFrame(routes).sort_values("transport_saved_inr", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from forecast import estimate_medicine_demand, load_model_artifact, predict_outbreaks
    from inventory import analyze_inventory, compute_inventory_kpis

    artifact = load_model_artifact()

    for label, kwargs in [
        ("LATEST BASELINE", {"mode": "latest"}),
        ("MONSOON PEAK + SURGE", {"mode": "monsoon_peak", "rainfall_boost": 20.0, "humidity_boost": 5.0, "opd_mult": 1.2}),
    ]:
        print(f"\n================ {label} ================")
        fc = predict_outbreaks(model_artifact=artifact, **kwargs)
        dem = estimate_medicine_demand(fc)
        b_df, s_df = analyze_inventory(demand_df=dem)
        inv_k = compute_inventory_kpis(b_df, s_df)
        tr_df = optimize_redistribution(b_df, s_df)
        tr_k = compute_transfer_kpis(tr_df, inv_k)

        print("Inventory KPIs :", inv_k)
        print("Transfer  KPIs :", tr_k)
        if len(tr_df) > 0:
            show_cols = [
                "transfer_id", "transfer_type", "medicine_name",
                "from_phc", "to_phc", "quantity_moved",
                "distance_km", "value_saved_inr", "net_savings_inr", "priority_score",
            ]
            print("\nTop 10 Recommended Transfers:")
            print(tr_df[show_cols].head(10).to_string(index=False))
