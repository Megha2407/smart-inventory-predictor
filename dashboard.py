"""
Phase 5: Smart Inventory Demand Predictor - Dashboard
Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(page_title="Smart Inventory Demand Predictor", layout="wide")

# ---------------------------------------------------------
# LOGIN SYSTEM
# ---------------------------------------------------------
USERS = {
    "admin": "admin123",
    "megha": "megha2407",
    "shop1": "shop@123",
}

def login_page():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("## 📦 Smart Inventory Demand Predictor")
        st.markdown("#### Please login to continue")
        st.markdown("---")

        username = st.text_input("👤 Username", placeholder="Enter username")
        password = st.text_input("🔒 Password", type="password", placeholder="Enter password")

        st.markdown("<br>", unsafe_allow_html=True)
        login_btn = st.button("Login", use_container_width=True)

        if login_btn:
            if username in USERS and USERS[username] == password:
                st.session_state["logged_in"] = True
                st.session_state["username"] = username
                st.rerun()
            else:
                st.error("❌ Invalid username or password")

        st.markdown("---")
        st.markdown("**Demo credentials:**")
        st.markdown("- Username: `admin` / Password: `admin123`")
        st.markdown("- Username: `megha` / Password: `megha2407`")

def logout():
    st.session_state["logged_in"] = False
    st.session_state["username"] = ""
    st.rerun()

# Check login state
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
    st.session_state["username"] = ""

if not st.session_state["logged_in"]:
    login_page()
    st.stop()

# ---------------------------------------------------------
# MAIN APP (only shown after login)
# ---------------------------------------------------------

# Top bar with welcome + logout
col_title, col_user = st.columns([4, 1])
with col_title:
    st.title("📦 Smart Inventory Demand Predictor")
    st.caption("Forecast demand and get inventory recommendations for your shop")
with col_user:
    st.markdown(f"<br>👤 **{st.session_state['username']}**", unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True):
        logout()

st.markdown("---")

# ---------------------------------------------------------
# Load data and models (cached)
# ---------------------------------------------------------
FEATURES = [
    "temp_max", "temp_min", "precipitation",
    "is_holiday", "has_event", "day_of_week", "month", "is_weekend",
    "lag_1", "lag_7", "rolling_mean_7"
]

PRODUCT_NAMES = {
    "P001": "Rice (10kg)",
    "P002": "Cooking Oil (1L)",
    "P003": "Milk (1L)",
    "P004": "Soap",
    "P005": "Biscuits"
}

@st.cache_data
def load_data():
    return pd.read_csv("merged_dataset.csv", parse_dates=["date"])

@st.cache_resource
def load_models(products):
    return {p: joblib.load(f"xgb_model_{p}.pkl") for p in products}

df = load_data()
PRODUCTS = sorted(df["product_id"].unique())
models = load_models(PRODUCTS)

# ---------------------------------------------------------
# Forecast function
# ---------------------------------------------------------
def forecast_product(product_id, horizon_days, future_inputs):
    model = models[product_id]
    history = df[df["product_id"] == product_id].sort_values("date").reset_index(drop=True)
    last_sales = history["units_sold"].tolist()

    future_inputs = future_inputs.copy()
    future_inputs["day_of_week"] = future_inputs["date"].dt.dayofweek
    future_inputs["month"] = future_inputs["date"].dt.month
    future_inputs["is_weekend"] = future_inputs["day_of_week"].isin([5, 6]).astype(int)

    predictions = []
    sales_history = last_sales.copy()

    for _, row in future_inputs.iterrows():
        lag_1 = sales_history[-1]
        lag_7 = sales_history[-7] if len(sales_history) >= 7 else np.mean(sales_history)
        rolling_mean_7 = np.mean(sales_history[-7:])

        feature_row = pd.DataFrame([{
            "temp_max": row["temp_max"],
            "temp_min": row["temp_min"],
            "precipitation": row["precipitation"],
            "is_holiday": row["is_holiday"],
            "has_event": row["has_event"],
            "day_of_week": row["day_of_week"],
            "month": row["month"],
            "is_weekend": row["is_weekend"],
            "lag_1": lag_1,
            "lag_7": lag_7,
            "rolling_mean_7": rolling_mean_7
        }])[FEATURES]

        pred = max(0, model.predict(feature_row)[0])
        predictions.append(pred)
        sales_history.append(pred)

    result = future_inputs[["date"]].copy()
    result["predicted_demand"] = predictions
    return result


def build_future_inputs(product_id, horizon_days, event_days, temp_override, precip_override):
    history = df[df["product_id"] == product_id].sort_values("date")
    last_date = history["date"].max()

    avg_temp_max = history["temp_max"].tail(30).mean() if temp_override is None else temp_override
    avg_temp_min = avg_temp_max - 6
    avg_precip = history["precipitation"].tail(30).mean() if precip_override is None else precip_override

    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon_days)

    has_event = np.zeros(horizon_days, dtype=int)
    for d in event_days:
        if 0 <= d < horizon_days:
            has_event[d] = 1

    return pd.DataFrame({
        "date": future_dates,
        "temp_max": avg_temp_max,
        "temp_min": avg_temp_min,
        "precipitation": avg_precip,
        "is_holiday": 0,
        "has_event": has_event,
    })


# ---------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------
st.sidebar.header("Controls")

product = st.sidebar.selectbox(
    "Select Product",
    PRODUCTS,
    format_func=lambda p: f"{p} - {PRODUCT_NAMES.get(p, p)}"
)

horizon = st.sidebar.slider("Forecast Horizon (days)", min_value=7, max_value=30, value=14)

current_stock = st.sidebar.number_input(
    "Current Stock Level", min_value=0, value=400, step=10
)

st.sidebar.subheader("Scenario: What-If Inputs")

temp_adjust = st.sidebar.checkbox("Override temperature")
temp_value = None
if temp_adjust:
    temp_value = st.sidebar.slider("Forecast Max Temp (°C)", 20, 45, 32)

precip_adjust = st.sidebar.checkbox("Override precipitation")
precip_value = None
if precip_adjust:
    precip_value = st.sidebar.slider("Forecast Precipitation (mm)", 0, 50, 5)

st.sidebar.write("Mark event/festival days (1-indexed, comma separated):")
event_days_input = st.sidebar.text_input("e.g. 1,2,3", value="")
event_days = []
if event_days_input.strip():
    try:
        event_days = [int(x.strip()) - 1 for x in event_days_input.split(",") if x.strip()]
    except ValueError:
        st.sidebar.error("Please enter comma-separated numbers e.g. 1,2,3")

# ---------------------------------------------------------
# Run forecast
# ---------------------------------------------------------
future_inputs = build_future_inputs(product, horizon, event_days, temp_value, precip_value)
forecast = forecast_product(product, horizon, future_inputs)
forecast["predicted_demand"] = forecast["predicted_demand"].round(1)

history_data = df[df["product_id"] == product].tail(60)
error_std = (history_data["units_sold"] - history_data["rolling_mean_7"]).std()
Z_SCORE = 1.65
safety_stock = error_std * Z_SCORE

total_forecast_demand = forecast["predicted_demand"].sum()
recommended_stock = total_forecast_demand + safety_stock

# ---------------------------------------------------------
# Top metrics
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Product", f"{product} - {PRODUCT_NAMES.get(product, product)}")
col2.metric(f"Total Forecast ({horizon}d)", f"{total_forecast_demand:.0f} units")
col3.metric("Recommended Stock", f"{recommended_stock:.0f} units")

if current_stock < recommended_stock:
    col4.metric("Status", "⚠️ Stockout Risk", delta=f"-{recommended_stock - current_stock:.0f} units short")
elif current_stock > recommended_stock * 1.5:
    col4.metric("Status", "📦 Overstock Risk", delta=f"+{current_stock - recommended_stock:.0f} excess")
else:
    col4.metric("Status", "✅ OK")

# ---------------------------------------------------------
# Chart
# ---------------------------------------------------------
st.subheader(f"Historical vs Forecasted Demand — {PRODUCT_NAMES.get(product, product)}")

fig = go.Figure()
fig.add_trace(go.Scatter(x=history_data["date"], y=history_data["units_sold"], mode="lines", name="Historical"))
fig.add_trace(go.Scatter(x=forecast["date"], y=forecast["predicted_demand"], mode="lines+markers", name="Forecast", line=dict(dash="dash")))

event_dates = forecast.loc[forecast["date"].isin(
    future_inputs.loc[future_inputs["has_event"] == 1, "date"]
), "date"]
if len(event_dates) > 0:
    fig.add_trace(go.Scatter(
        x=event_dates,
        y=forecast.loc[forecast["date"].isin(event_dates), "predicted_demand"],
        mode="markers", name="Event Day",
        marker=dict(size=12, symbol="star", color="orange")
    ))

fig.update_layout(xaxis_title="Date", yaxis_title="Units Sold", height=450)
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# Forecast table
# ---------------------------------------------------------
st.subheader("Forecast Detail")
display_table = forecast.copy()
display_table["date"] = display_table["date"].dt.strftime("%Y-%m-%d (%a)")
display_table["event_day"] = future_inputs["has_event"].map({1: "Yes", 0: "No"}).values
st.dataframe(display_table, use_container_width=True)

# ---------------------------------------------------------
# All products summary
# ---------------------------------------------------------
st.subheader("All Products — 14-Day Summary")

summary_rows = []
for p in PRODUCTS:
    f_inputs = build_future_inputs(p, 14, [], None, None)
    f_result = forecast_product(p, 14, f_inputs)
    h = df[df["product_id"] == p].tail(60)
    e_std = (h["units_sold"] - h["rolling_mean_7"]).std()
    rec_stock = f_result["predicted_demand"].sum() + e_std * Z_SCORE
    summary_rows.append({
        "Product": f"{p} - {PRODUCT_NAMES.get(p, p)}",
        "14-Day Forecast (units)": round(f_result["predicted_demand"].sum(), 0),
        "Recommended Stock (units)": round(rec_stock, 0)
    })

st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
st.caption("Built with Streamlit + XGBoost | Smart Inventory Demand Predictor")