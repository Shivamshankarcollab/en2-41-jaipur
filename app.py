import folium
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from forecast import (
    estimate_medicine_demand,
    load_model_artifact,
    load_reference_data,
    predict_outbreaks,
)
from inventory import analyze_inventory, compute_inventory_kpis
from redistribute import compute_transfer_kpis, optimize_redistribution

st.set_page_config(
    page_title="EN2-41 Jaipur | AI Supply Chain Layer for e-Aushadhi",
    page_icon="🏥",
    layout="wide",
)


@st.cache_resource
def get_model_and_data():
    artifact = load_model_artifact()
    phc_df, hist_df = load_reference_data()
    return artifact, phc_df, hist_df


def format_inr(value):
    return f"₹{value:,.0f}"


def build_jaipur_map(phc_df, summary_df, transfers_df, med_filter, type_filter):
    m = folium.Map(location=[27.02, 75.80], zoom_start=9, tiles="OpenStreetMap")

    # Filter transfer lines
    tr_plot = transfers_df.copy()
    if med_filter != "All Medicines":
        tr_plot = tr_plot[tr_plot["medicine_name"] == med_filter]
    if type_filter != "All Types":
        tr_plot = tr_plot[tr_plot["transfer_type"] == type_filter]

    # Draw transfer routes first so PHC markers sit cleanly on top
    for _, row in tr_plot.iterrows():
        is_rescue = row["transfer_type"] == "EXPIRY_RESCUE"
        line_color = "#15803d" if is_rescue else "#2563eb"
        dash = None if is_rescue else "6, 6"
        weight = float(np.clip(2.0 + row["quantity_moved"] / 900.0, 2.0, 6.0))
        tip = (
            f"{row['transfer_id']} ({row['transfer_type']}): "
            f"{row['from_phc']} → {row['to_phc']} | "
            f"{row['medicine_name']} ({int(row['quantity_moved'])} units, {row['est_road_km']} km)"
        )
        folium.PolyLine(
            locations=[[row["from_lat"], row["from_lon"]], [row["to_lat"], row["to_lon"]]],
            color=line_color,
            weight=weight,
            opacity=0.78,
            dash_array=dash,
            tooltip=tip,
        ).add_to(m)

    # Filter summary for marker status
    s_plot = summary_df.copy()
    if med_filter != "All Medicines":
        s_plot = s_plot[s_plot["medicine_name"] == med_filter]

    for _, phc in phc_df.iterrows():
        pid = phc["phc_id"]
        sub = s_plot[s_plot["phc_id"] == pid]
        statuses = set(sub["stock_status"].tolist()) if len(sub) > 0 else set()
        at_risk_val = float(sub["at_risk_value_inr"].sum()) if len(sub) > 0 else 0.0
        shortage_u = int(sub["shortage_units"].sum()) if len(sub) > 0 else 0
        min_dos = float(sub["days_of_stock"].min()) if len(sub) > 0 else 0.0

        if "CRITICAL_LOW" in statuses:
            color, label = "#dc2626", "CRITICAL_LOW"
            radius = 11
        elif "LOW_STOCK" in statuses:
            color, label = "#ea580c", "LOW_STOCK"
            radius = 9
        elif "SURPLUS_AT_RISK" in statuses or at_risk_val > 0:
            color, label = "#7c3aed", "AT_RISK_DONOR"
            radius = 9
        else:
            color, label = "#16a34a", "HEALTHY"
            radius = 8

        popup_html = (
            f"<b>{phc['phc_name']}</b> ({pid})<br>"
            f"Status: <b>{label}</b><br>"
            f"Min Days of Stock: {min_dos:.1f}d<br>"
            f"Shortage Units: {shortage_u:,}<br>"
            f"At-Risk Value: ₹{at_risk_val:,.0f}"
        )
        folium.CircleMarker(
            location=[float(phc["lat"]), float(phc["lon"])],
            radius=radius,
            color="#111827",
            weight=1.5,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            tooltip=f"{phc['phc_name']} — {label}",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(m)

    return m


# ------------------------------------------------------------------
# Load resources & sidebar controls
# ------------------------------------------------------------------
artifact, phc_df, hist_df = get_model_and_data()

st.sidebar.title("Control Panel")
st.sidebar.caption("Simulate outbreak scenarios & logistics rules")

scenario_label = st.sidebar.radio(
    "Baseline Scenario",
    ["Latest Baseline (Winter)", "Monsoon Peak (Aug–Sep)"],
    index=1,
)
mode = "monsoon_peak" if "Monsoon" in scenario_label else "latest"

st.sidebar.subheader("Outbreak What-If Sliders")
default_rain = 20 if mode == "monsoon_peak" else 0
default_hum = 5 if mode == "monsoon_peak" else 0
default_opd = 1.2 if mode == "monsoon_peak" else 1.0

rainfall_boost = st.sidebar.slider("Rainfall Surge (+mm, 2w lag)", 0, 80, default_rain, step=5)
humidity_boost = st.sidebar.slider("Humidity Boost (+%)", 0, 25, default_hum, step=1)
opd_mult = st.sidebar.slider("OPD Fever Footfall Multiplier", 0.8, 2.0, default_opd, step=0.1)
fest_opt = st.sidebar.selectbox(
    "Festival / Migration Flag",
    ["Auto (From Data)", "Force ON (1)", "Force OFF (0)"],
)
festival_flag = None if "Auto" in fest_opt else (1 if "ON" in fest_opt else 0)

st.sidebar.subheader("Inventory & Redistribution")
coverage_days = st.sidebar.slider("Target Stock Buffer (Days)", 14, 35, 21, step=1)
max_distance_km = st.sidebar.slider("Max Transfer Distance (km)", 40, 150, 120, step=10)
min_transfer_units = st.sidebar.slider("Min Transfer Batch (Units)", 10, 100, 20, step=10)

# ------------------------------------------------------------------
# Run full pipeline (Phase 1 -> Phase 2 -> Phase 3)
# ------------------------------------------------------------------
forecast_df = predict_outbreaks(
    mode=mode,
    rainfall_boost=float(rainfall_boost),
    humidity_boost=float(humidity_boost),
    opd_mult=float(opd_mult),
    festival_flag=festival_flag,
    model_artifact=artifact,
    phc_df=phc_df,
    hist_df=hist_df,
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
    max_distance_km=float(max_distance_km),
    min_transfer_units=int(min_transfer_units),
    donor_reserve_days=coverage_days,
)
tr_kpis = compute_transfer_kpis(transfers_df, inv_kpis)

# ------------------------------------------------------------------
# Header & Top KPI Row
# ------------------------------------------------------------------
st.title("🏥 Jaipur District PHC — AI Drug Supply Chain Optimizer")
st.caption(
    "EN2-41 Prototype · Predictive AI layer complementing e-Aushadhi (DVDMS) / MNDY "
    "for outbreak forecasting, FEFO expiry prevention & inter-PHC redistribution."
)

high_risk_alerts = int((forecast_df["risk_level"] == "High").sum())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("At-Risk Stock Value", format_inr(inv_kpis["total_at_risk_value_inr"]), f"{inv_kpis['at_risk_batches']} batches")
k2.metric("Net Expiry Savings", format_inr(tr_kpis["net_expiry_savings_inr"]), f"{tr_kpis['waste_reduction_pct']}% rescued")
k3.metric("Shortage Coverage", f"{tr_kpis['shortage_coverage_pct']}%", f"{tr_kpis['shortage_units_filled']:,} units filled")
k4.metric("Planned Transfers", f"{tr_kpis['total_transfers']}", f"{tr_kpis['expiry_rescue_transfers']} rescue · {tr_kpis['stockout_relief_transfers']} relief")
k5.metric("High-Risk Alerts", f"{high_risk_alerts}", f"{inv_kpis['critical_low_items']} critical stock items")

st.info(
    "Note: Numbers use synthetic 12-PHC Jaipur datasets for hackathon prototyping. "
    "Real-world field rescue percentages generally differ due to pack sizes, cold-chain rules, and approval lead times."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ District Overview & Map",
    "📈 Outbreak Forecast (XGBoost)",
    "📦 FEFO Inventory & Expiry",
    "🚚 Redistribution Action Plan",
])

# ------------------------------------------------------------------
# TAB 1: Map & Overview
# ------------------------------------------------------------------
with tab1:
    st.subheader("Jaipur PHC Redistribution Network")
    c_f1, c_f2 = st.columns(2)
    med_options = ["All Medicines"] + sorted(summary_df["medicine_name"].unique().tolist())
    map_med = c_f1.selectbox("Filter Map by Medicine", med_options, key="map_med")
    map_type = c_f2.selectbox(
        "Filter Transfer Type",
        ["All Types", "EXPIRY_RESCUE", "STOCKOUT_RELIEF"],
        key="map_type",
    )

    jaipur_map = build_jaipur_map(phc_df, summary_df, transfers_df, map_med, map_type)
    st_folium(jaipur_map, width=1050, height=480, returned_objects=[])

    st.markdown(
        "**Map Legend:** "
        "🔴 Critical Low Stock (<10d) · "
        "🟠 Low Stock (10–18d) · "
        "🟣 Surplus / At-Risk Donor · "
        "🟢 Healthy PHC · "
        "**Green Solid Line:** Expiry Rescue · "
        "**Blue Dashed Line:** Stockout Relief"
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Top Critical Low-Stock Items**")
        low_tbl = summary_df[summary_df["stock_status"].isin(["CRITICAL_LOW", "LOW_STOCK"])].sort_values("days_of_stock")
        st.dataframe(
            low_tbl[["phc_name", "medicine_name", "days_of_stock", "shortage_units", "stock_status"]].head(10),
            hide_index=True,
        )
    with col_right:
        st.markdown("**Top At-Risk Expiry Batches**")
        risk_tbl = batch_df[batch_df["at_risk_units"] > 0].sort_values("at_risk_value_inr", ascending=False)
        st.dataframe(
            risk_tbl[["batch_id", "phc_name", "medicine_name", "days_to_expiry", "at_risk_units", "at_risk_value_inr"]].head(10),
            hide_index=True,
        )

# ------------------------------------------------------------------
# TAB 2: Outbreak Forecast (XGBoost)
# ------------------------------------------------------------------
with tab2:
    metrics = artifact["metrics"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Model R² (Time-Split Test)", f"{metrics['r2']:.4f}")
    m2.metric("MAE", f"{metrics['mae']:.2f} cases/week")
    m3.metric("RMSE", f"{metrics['rmse']:.2f} cases/week")

    c_g1, c_g2 = st.columns([3, 2])
    with c_g1:
        fig_fc = px.bar(
            forecast_df.sort_values("predicted_cases", ascending=False),
            x="phc_name",
            y="predicted_cases",
            color="disease",
            barmode="group",
            title="Predicted Next-Week Cases by PHC & Disease",
            labels={"phc_name": "PHC", "predicted_cases": "Predicted Cases"},
        )
        fig_fc.update_layout(xaxis_tickangle=-35, height=400)
        st.plotly_chart(fig_fc)

    with c_g2:
        imp_df = pd.DataFrame({
            "feature": artifact["features"],
            "importance_pct": artifact["model"].feature_importances_ * 100.0,
        }).sort_values("importance_pct", ascending=True).tail(10)
        fig_imp = px.bar(
            imp_df,
            x="importance_pct",
            y="feature",
            orientation="h",
            title="Top XGBoost Feature Importances (%)",
            labels={"importance_pct": "Importance (%)", "feature": "Feature"},
        )
        fig_imp.update_layout(height=400)
        st.plotly_chart(fig_imp)

    st.markdown("**Detailed PHC Disease Forecast**")
    st.dataframe(
        forecast_df[
            ["phc_name", "disease", "prev_week_cases", "predicted_cases", "change_pct", "rainfall_input", "opd_input", "risk_level"]
        ],
        hide_index=True,
    )

    st.markdown("**Projected Extra Medicine Demand (Weekly & 4-Week)**")
    st.dataframe(demand_df.head(20), hide_index=True)

# ------------------------------------------------------------------
# TAB 3: FEFO Inventory & Expiry
# ------------------------------------------------------------------
with tab3:
    cf1, cf2, cf3 = st.columns(3)
    inv_phc = cf1.selectbox("Filter PHC", ["All PHCs"] + sorted(batch_df["phc_name"].unique().tolist()))
    inv_med = cf2.selectbox("Filter Medicine", med_options, key="inv_med")
    inv_stat = cf3.selectbox(
        "Batch Status",
        ["All Statuses", "AT_RISK", "NEAR_EXPIRY_WATCH", "HEALTHY", "EXPIRED"],
    )

    b_filt = batch_df.copy()
    if inv_phc != "All PHCs":
        b_filt = b_filt[b_filt["phc_name"] == inv_phc]
    if inv_med != "All Medicines":
        b_filt = b_filt[b_filt["medicine_name"] == inv_med]
    if inv_stat != "All Statuses":
        b_filt = b_filt[b_filt["batch_status"] == inv_stat]

    c_i1, c_i2 = st.columns(2)
    with c_i1:
        risk_agg = (
            batch_df[batch_df["at_risk_value_inr"] > 0]
            .groupby(["phc_name", "medicine_name"], as_index=False)["at_risk_value_inr"]
            .sum()
        )
        if len(risk_agg) > 0:
            fig_risk = px.bar(
                risk_agg,
                x="phc_name",
                y="at_risk_value_inr",
                color="medicine_name",
                title="At-Risk Stock Value (₹) by PHC",
                labels={"phc_name": "PHC", "at_risk_value_inr": "At-Risk Value (₹)"},
            )
            fig_risk.update_layout(xaxis_tickangle=-35, height=380)
            st.plotly_chart(fig_risk)
        else:
            st.success("No at-risk batches under current settings.")

    with c_i2:
        s_chart = summary_df.copy()
        if inv_med != "All Medicines":
            s_chart = s_chart[s_chart["medicine_name"] == inv_med]
        fig_dos = px.bar(
            s_chart.sort_values("days_of_stock").head(18),
            x="phc_name",
            y="days_of_stock",
            color="medicine_name",
            barmode="group",
            title="Lowest Days of Stock (Threshold: 10d Critical / 18d Low)",
            labels={"phc_name": "PHC", "days_of_stock": "Days of Stock"},
        )
        fig_dos.add_hline(y=10, line_dash="dash", line_color="red")
        fig_dos.add_hline(y=18, line_dash="dot", line_color="orange")
        fig_dos.update_layout(xaxis_tickangle=-35, height=380)
        st.plotly_chart(fig_dos)

    st.markdown("**FEFO Batch Queue (Sorted by Earliest Expiry)**")
    st.dataframe(
        b_filt.sort_values("days_to_expiry")[
            [
                "batch_id", "phc_name", "medicine_name", "fefo_rank",
                "quantity_available", "expiry_date", "days_to_expiry",
                "effective_daily_usage", "consumable_before_expiry",
                "at_risk_units", "at_risk_value_inr", "batch_status",
            ]
        ],
        hide_index=True,
    )

# ------------------------------------------------------------------
# TAB 4: Redistribution Action Plan
# ------------------------------------------------------------------
with tab4:
    st.subheader("Inter-PHC Redistribution Dispatch Plan")
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Gross Expiry Value Saved", format_inr(tr_kpis["gross_value_saved_inr"]))
    t2.metric("Rescue Transport Cost", format_inr(tr_kpis["rescue_transport_inr"]))
    t3.metric("Total Transport (All Routes)", format_inr(tr_kpis["total_transport_cost_inr"]))
    t4.metric("Total Units Moved", f"{tr_kpis['total_units_moved']:,}")

    rf1, rf2 = st.columns(2)
    tr_type_f = rf1.selectbox(
        "Filter Transfer Type",
        ["All Types", "EXPIRY_RESCUE", "STOCKOUT_RELIEF"],
        key="tr_type_f",
    )
    tr_med_f = rf2.selectbox("Filter Medicine", med_options, key="tr_med_f")

    t_filt = transfers_df.copy()
    if tr_type_f != "All Types":
        t_filt = t_filt[t_filt["transfer_type"] == tr_type_f]
    if tr_med_f != "All Medicines":
        t_filt = t_filt[t_filt["medicine_name"] == tr_med_f]

    if len(t_filt) > 0:
        show_cols = [
            "transfer_id", "transfer_type", "batch_id", "medicine_name",
            "from_phc", "to_phc", "quantity_moved", "shortage_covered",
            "days_to_expiry", "est_road_km", "transit_days",
            "value_saved_inr", "est_transport_inr", "net_savings_inr",
            "priority_score", "reason",
        ]
        st.dataframe(t_filt[show_cols], hide_index=True)

        csv_bytes = t_filt[show_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Dispatch Plan (CSV)",
            data=csv_bytes,
            file_name="jaipur_phc_redistribution_plan.csv",
            mime="text/csv",
        )
    else:
        st.info("No transfers match the selected filters.")
