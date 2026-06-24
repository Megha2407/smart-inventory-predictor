"""
Phase 5: Smart Inventory Demand Predictor - Dashboard (Enhanced with Visualizations)
Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(page_title="Smart Inventory Demand Predictor", layout="wide")

# Custom CSS for clean light theme
st.markdown("""
<style>
    .stMetric { background: #f8f9ff; border-radius: 12px; padding: 12px; }
    .section-header { color: #4f46e5; font-size: 1.1rem; font-weight: 600; margin-top: 1rem; }
</style>
""", unsafe_allow_html=True)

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

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
    st.session_state["username"] = ""

if not st.session_state["logged_in"]:
    login_page()
    st.stop()

# ---------------------------------------------------------
# MAIN APP
# ---------------------------------------------------------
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

PRODUCT_COLORS = {
    "P001": "#4f46e5",
    "P002": "#7c3aed",
    "P003": "#06b6d4",
    "P004": "#10b981",
    "P005": "#f59e0b"
}

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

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
# Forecast helpers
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
# CHART 1: Historical vs Forecasted Demand (with confidence band)
# ---------------------------------------------------------
st.subheader(f"📈 Historical vs Forecasted Demand — {PRODUCT_NAMES.get(product, product)}")

upper_band = forecast["predicted_demand"] + error_std
lower_band = (forecast["predicted_demand"] - error_std).clip(lower=0)

fig_main = go.Figure()

# Historical line
fig_main.add_trace(go.Scatter(
    x=history_data["date"], y=history_data["units_sold"],
    mode="lines", name="Historical Sales",
    line=dict(color="#4f46e5", width=2)
))

# Confidence band
fig_main.add_trace(go.Scatter(
    x=pd.concat([forecast["date"], forecast["date"][::-1]]),
    y=pd.concat([upper_band, lower_band[::-1]]),
    fill="toself", fillcolor="rgba(124,58,237,0.12)",
    line=dict(color="rgba(0,0,0,0)"),
    name="Confidence Band", showlegend=True
))

# Forecast line
fig_main.add_trace(go.Scatter(
    x=forecast["date"], y=forecast["predicted_demand"],
    mode="lines+markers", name="Forecasted Demand",
    line=dict(color="#7c3aed", width=2.5, dash="dash"),
    marker=dict(size=6)
))

# Event day markers
event_dates = forecast.loc[forecast["date"].isin(
    future_inputs.loc[future_inputs["has_event"] == 1, "date"]
), "date"]
if len(event_dates) > 0:
    fig_main.add_trace(go.Scatter(
        x=event_dates,
        y=forecast.loc[forecast["date"].isin(event_dates), "predicted_demand"],
        mode="markers", name="Event Day",
        marker=dict(size=14, symbol="star", color="#f59e0b")
    ))

fig_main.update_layout(
    xaxis_title="Date", yaxis_title="Units Sold", height=420,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    plot_bgcolor="white", paper_bgcolor="white",
    xaxis=dict(gridcolor="#f0f0f0"), yaxis=dict(gridcolor="#f0f0f0")
)
st.plotly_chart(fig_main, use_container_width=True)

# ---------------------------------------------------------
# CHART 2 & 3: Weekly Pattern + Monthly Trend (side by side)
# ---------------------------------------------------------
st.subheader("📊 Sales Patterns & Trends")
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**Average Sales by Day of Week**")
    prod_hist = df[df["product_id"] == product].copy()
    prod_hist["dow"] = prod_hist["date"].dt.dayofweek
    weekly_avg = prod_hist.groupby("dow")["units_sold"].mean().reset_index()
    weekly_avg["day_name"] = weekly_avg["dow"].map(lambda d: DAY_NAMES[d])

    fig_weekly = go.Figure(go.Bar(
        x=weekly_avg["day_name"],
        y=weekly_avg["units_sold"].round(1),
        marker_color=[
            "#4f46e5" if d in [5, 6] else "#a5b4fc"
            for d in weekly_avg["dow"]
        ],
        text=weekly_avg["units_sold"].round(0),
        textposition="outside"
    ))
    fig_weekly.update_layout(
        xaxis_title="Day", yaxis_title="Avg Units Sold", height=320,
        showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(gridcolor="#f0f0f0"),
        margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_weekly, use_container_width=True)
    st.caption("Darker bars = weekends")

with col_right:
    st.markdown("**Monthly Sales Trend**")
    prod_hist["month_num"] = prod_hist["date"].dt.month
    monthly_avg = prod_hist.groupby("month_num")["units_sold"].mean().reset_index()
    monthly_avg["month_name"] = monthly_avg["month_num"].map(lambda m: MONTH_NAMES[m - 1])

    fig_monthly = go.Figure(go.Bar(
        x=monthly_avg["month_name"],
        y=monthly_avg["units_sold"].round(1),
        marker_color="#7c3aed",
        text=monthly_avg["units_sold"].round(0),
        textposition="outside"
    ))
    fig_monthly.update_layout(
        xaxis_title="Month", yaxis_title="Avg Units Sold", height=320,
        showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(gridcolor="#f0f0f0"),
        margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_monthly, use_container_width=True)

# ---------------------------------------------------------
# CHART 4: Weather Impact — Scatter (temp vs demand)
# ---------------------------------------------------------
st.subheader("🌡️ Weather Impact on Demand")
col_w1, col_w2 = st.columns(2)

with col_w1:
    st.markdown("**Temperature vs Demand**")
    fig_temp = go.Figure()
    for is_wknd, label, color in [(0, "Weekday", "#4f46e5"), (1, "Weekend", "#f59e0b")]:
        subset = prod_hist[prod_hist["is_weekend"] == is_wknd]
        fig_temp.add_trace(go.Scatter(
            x=subset["temp_max"], y=subset["units_sold"],
            mode="markers", name=label,
            marker=dict(color=color, opacity=0.5, size=5)
        ))
    # Polynomial trendline using numpy
    _x = prod_hist["temp_max"].values
    _y = prod_hist["units_sold"].values
    _sort_idx = np.argsort(_x)
    _coeffs = np.polyfit(_x, _y, 2)
    _x_line = np.linspace(_x.min(), _x.max(), 100)
    _y_line = np.polyval(_coeffs, _x_line)
    fig_temp.add_trace(go.Scatter(
        x=_x_line, y=_y_line, mode="lines",
        name="Trend", line=dict(color="#ef4444", width=2)
    ))
    fig_temp.update_layout(
        xaxis_title="Max Temp (°C)", yaxis_title="Units Sold",
        height=320, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(gridcolor="#f0f0f0"), xaxis=dict(gridcolor="#f0f0f0"),
        margin=dict(t=20, b=20),
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig_temp, use_container_width=True)

with col_w2:
    st.markdown("**Precipitation vs Demand**")
    fig_precip = go.Figure()
    for is_hol, label, color in [(0, "Normal", "#06b6d4"), (1, "Holiday", "#f59e0b")]:
        subset = prod_hist[prod_hist["is_holiday"] == is_hol]
        fig_precip.add_trace(go.Scatter(
            x=subset["precipitation"], y=subset["units_sold"],
            mode="markers", name=label,
            marker=dict(color=color, opacity=0.5, size=5)
        ))
    # Polynomial trendline using numpy
    _x2 = prod_hist["precipitation"].values
    _y2 = prod_hist["units_sold"].values
    _coeffs2 = np.polyfit(_x2, _y2, 2)
    _x2_line = np.linspace(_x2.min(), _x2.max(), 100)
    _y2_line = np.polyval(_coeffs2, _x2_line)
    fig_precip.add_trace(go.Scatter(
        x=_x2_line, y=_y2_line, mode="lines",
        name="Trend", line=dict(color="#ef4444", width=2)
    ))
    fig_precip.update_layout(
        xaxis_title="Precipitation (mm)", yaxis_title="Units Sold",
        height=320, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(gridcolor="#f0f0f0"), xaxis=dict(gridcolor="#f0f0f0"),
        margin=dict(t=20, b=20),
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig_precip, use_container_width=True)

# ---------------------------------------------------------
# CHART 5: All Products Comparison — grouped bar
# ---------------------------------------------------------
st.subheader("🛒 All Products — Demand Comparison")

all_monthly = []
for p in PRODUCTS:
    ph = df[df["product_id"] == p].copy()
    ph["month_num"] = ph["date"].dt.month
    monthly = ph.groupby("month_num")["units_sold"].mean().reset_index()
    monthly["product"] = PRODUCT_NAMES.get(p, p)
    monthly["color"] = PRODUCT_COLORS.get(p, "#888")
    all_monthly.append(monthly)

all_monthly_df = pd.concat(all_monthly)
all_monthly_df["month_name"] = all_monthly_df["month_num"].map(lambda m: MONTH_NAMES[m - 1])

fig_compare = px.bar(
    all_monthly_df, x="month_name", y="units_sold",
    color="product",
    barmode="group",
    color_discrete_map={PRODUCT_NAMES.get(p, p): PRODUCT_COLORS.get(p, "#888") for p in PRODUCTS},
    labels={"units_sold": "Avg Units Sold", "month_name": "Month", "product": "Product"}
)
fig_compare.update_layout(
    height=380, plot_bgcolor="white", paper_bgcolor="white",
    yaxis=dict(gridcolor="#f0f0f0"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(t=30, b=20)
)
st.plotly_chart(fig_compare, use_container_width=True)

# ---------------------------------------------------------
# CHART 6: Holiday & Event Impact — Box plots
# ---------------------------------------------------------
st.subheader("🎉 Holiday & Event Impact on Demand")
col_h1, col_h2 = st.columns(2)

with col_h1:
    st.markdown("**Holiday vs Normal Days**")
    prod_hist["Holiday"] = prod_hist["is_holiday"].map({1: "Holiday", 0: "Normal"})
    fig_hol = px.box(
        prod_hist, x="Holiday", y="units_sold",
        color="Holiday",
        color_discrete_map={"Holiday": "#f59e0b", "Normal": "#4f46e5"},
        labels={"units_sold": "Units Sold"}
    )
    fig_hol.update_layout(
        height=320, showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(gridcolor="#f0f0f0"), margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_hol, use_container_width=True)

with col_h2:
    st.markdown("**Event Days vs Normal Days**")
    prod_hist["Event"] = prod_hist["has_event"].map({1: "Event Day", 0: "Normal"})
    fig_evt = px.box(
        prod_hist, x="Event", y="units_sold",
        color="Event",
        color_discrete_map={"Event Day": "#10b981", "Normal": "#4f46e5"},
        labels={"units_sold": "Units Sold"}
    )
    fig_evt.update_layout(
        height=320, showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(gridcolor="#f0f0f0"), margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_evt, use_container_width=True)

# ---------------------------------------------------------
# CHART 7: 30-day rolling average for all products
# ---------------------------------------------------------
st.subheader("📉 30-Day Rolling Average — All Products")

fig_rolling = go.Figure()
for p in PRODUCTS:
    ph = df[df["product_id"] == p].sort_values("date").copy()
    ph["rolling30"] = ph["units_sold"].rolling(30).mean()
    fig_rolling.add_trace(go.Scatter(
        x=ph["date"], y=ph["rolling30"],
        mode="lines", name=PRODUCT_NAMES.get(p, p),
        line=dict(color=PRODUCT_COLORS.get(p, "#888"), width=2)
    ))

fig_rolling.update_layout(
    xaxis_title="Date", yaxis_title="30-Day Rolling Avg (units)",
    height=380, plot_bgcolor="white", paper_bgcolor="white",
    xaxis=dict(gridcolor="#f0f0f0"), yaxis=dict(gridcolor="#f0f0f0"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
st.plotly_chart(fig_rolling, use_container_width=True)

# ---------------------------------------------------------
# Forecast detail table
# ---------------------------------------------------------
st.subheader("📋 Forecast Detail")
display_table = forecast.copy()
display_table["date"] = display_table["date"].dt.strftime("%Y-%m-%d (%a)")
display_table["event_day"] = future_inputs["has_event"].map({1: "✅ Yes", 0: "No"}).values
display_table["upper_bound"] = upper_band.round(1).values
display_table["lower_bound"] = lower_band.round(1).values
st.dataframe(display_table, use_container_width=True)

# ---------------------------------------------------------
# All products 14-day summary
# ---------------------------------------------------------
st.subheader("📦 All Products — 14-Day Summary")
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
        "Safety Stock": round(e_std * Z_SCORE, 0),
        "Recommended Stock (units)": round(rec_stock, 0)
    })
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

st.markdown("---")
st.caption("Built with Streamlit + XGBoost | Smart Inventory Demand Predictor | Megha2407")