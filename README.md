# EN2-41: Jaipur PHC AI Drug Supply Chain Optimizer

Predictive AI layer designed to complement Rajasthan's **e-Aushadhi (DVDMS)** workflow for Jaipur district PHCs:
1. **Outbreak Forecasting (`forecast.py`):** XGBoost regressor trained on synthetic 104-week Jaipur seasonal data (80/20 time-based split — Test R2: `0.9036`, MAE: `3.11`, RMSE: `4.21` cases/week).
2. **FEFO Inventory & Expiry Tracking (`inventory.py`):** First-Expired, First-Out batch simulation computing `at_risk_units`, `days_of_stock`, and `shortage_units`.
3. **Smart Redistribution Engine (`redistribute.py`):** Two-pass Haversine distance optimizer (`EXPIRY_RESCUE` and `STOCKOUT_RELIEF`) with anti-cascading-expiry checks.

## Project Structure
- `generate_data.py` — Generates synthetic `data/*.csv` datasets (12 PHCs, 81 batches, 3,744 weekly rows)
- `train_model.py` — Trains and saves `models/outbreak_model.pkl`
- `forecast.py`, `inventory.py`, `redistribute.py` — Core backend engines
- `server.py` + `templates/index.html` — Custom Starlette/Uvicorn dashboard (Leaflet + Chart.js)
- `app.py` — Alternative Streamlit + Plotly + Folium dashboard

## Quick Start
~~~bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
# macOS users: run `brew install libomp` if XGBoost asks for libomp.dylib

# Optional (already generated in data/ & models/)
python3 generate_data.py
python3 train_model.py

# Run custom web dashboard -> http://127.0.0.1:8000
python3 server.py

# Or run Streamlit version -> http://localhost:8501
streamlit run app.py
~~~

*Note: Uses synthetic 12-PHC Jaipur datasets for hackathon prototyping. Real-world rescue rates typically differ due to pack sizes, cold-chain rules, and approval lead times.*
