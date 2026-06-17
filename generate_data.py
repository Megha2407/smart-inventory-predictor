"""
Phase 1: Data Collection & Preparation
Generates synthetic sales data + synthetic weather (replace with Open-Meteo if you have internet access)
+ real Indian holidays + manual Chennai-relevant events, then merges everything.
"""

import pandas as pd
import numpy as np
import holidays

np.random.seed(42)

START_DATE = "2023-01-01"
END_DATE = "2024-12-31"
PRODUCTS = ["P001", "P002", "P003", "P004", "P005"]
PRODUCT_NAMES = {
    "P001": "Rice (10kg)",
    "P002": "Cooking Oil (1L)",
    "P003": "Milk (1L)",
    "P004": "Soap",
    "P005": "Biscuits"
}
LATITUDE, LONGITUDE = 13.08, 80.27  # Chennai

dates = pd.date_range(START_DATE, END_DATE, freq="D")

# ---------------------------------------------------------
# 1. SALES DATA (synthetic, with trend + weekly seasonality + noise)
# ---------------------------------------------------------
sales_rows = []
base_demand = {"P001": 50, "P002": 40, "P003": 80, "P004": 30, "P005": 60}

for product in PRODUCTS:
    base = base_demand[product]
    for i, date in enumerate(dates):
        trend = i * 0.01  # slow upward trend
        weekly = 10 * np.sin(2 * np.pi * date.dayofweek / 7)  # weekly pattern
        weekend_boost = 15 if date.dayofweek in [5, 6] else 0
        monthly = 8 * np.sin(2 * np.pi * date.month / 12)  # yearly seasonality
        noise = np.random.normal(0, 5)
        units_sold = max(0, int(base + trend + weekly + weekend_boost + monthly + noise))
        sales_rows.append([date, product, units_sold])

sales_df = pd.DataFrame(sales_rows, columns=["date", "product_id", "units_sold"])
sales_df.to_csv("sales.csv", index=False)
print(f"sales.csv -> {sales_df.shape}")

# ---------------------------------------------------------
# 2. WEATHER DATA (synthetic, Chennai-like seasonal pattern)
# Replace this block with Open-Meteo API call if you have internet access:
# url = f"https://archive-api.open-meteo.com/v1/archive?latitude={LATITUDE}&longitude={LONGITUDE}&start_date={START_DATE}&end_date={END_DATE}&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=Asia/Kolkata"
# ---------------------------------------------------------
weather_rows = []
for date in dates:
    # Chennai: hot most of year, monsoon rain Oct-Dec
    day_of_year = date.dayofyear
    temp_max = 30 + 6 * np.sin(2 * np.pi * (day_of_year - 100) / 365) + np.random.normal(0, 1.5)
    temp_min = temp_max - 6 - np.random.normal(0, 1)
    # Monsoon months (Oct, Nov, Dec) -> higher rain probability
    if date.month in [10, 11, 12]:
        precipitation = max(0, np.random.exponential(8))
    elif date.month in [6, 7, 8, 9]:
        precipitation = max(0, np.random.exponential(3))
    else:
        precipitation = max(0, np.random.exponential(0.5))
    weather_rows.append([date, round(temp_max, 1), round(temp_min, 1), round(precipitation, 1)])

weather_df = pd.DataFrame(weather_rows, columns=["date", "temp_max", "temp_min", "precipitation"])
weather_df.to_csv("weather.csv", index=False)
print(f"weather.csv -> {weather_df.shape}")

# ---------------------------------------------------------
# 3. HOLIDAY DATA (real, from holidays library)
# ---------------------------------------------------------
in_holidays = holidays.India(years=[2023, 2024])
holiday_rows = [[pd.Timestamp(d), 1, name] for d, name in in_holidays.items()]
holidays_df = pd.DataFrame(holiday_rows, columns=["date", "is_holiday", "holiday_name"])
holidays_df.to_csv("holidays.csv", index=False)
print(f"holidays.csv -> {holidays_df.shape}")

# ---------------------------------------------------------
# 4. LOCAL EVENTS DATA (manual, Chennai/Tamil Nadu relevant)
# ---------------------------------------------------------
events_data = [
    ("2023-01-14", "Pongal Festival", "festival"),
    ("2023-01-15", "Pongal Festival", "festival"),
    ("2023-01-16", "Pongal Festival", "festival"),
    ("2023-04-14", "Tamil New Year", "festival"),
    ("2023-08-30", "Vinayagar Chaturthi", "festival"),
    ("2023-10-24", "Diwali Shopping Season Start", "shopping"),
    ("2023-11-12", "Diwali", "festival"),
    ("2023-12-15", "Margazhi Music Season", "cultural"),
    ("2023-12-25", "Christmas Shopping", "shopping"),
    ("2024-01-14", "Pongal Festival", "festival"),
    ("2024-01-15", "Pongal Festival", "festival"),
    ("2024-01-16", "Pongal Festival", "festival"),
    ("2024-04-14", "Tamil New Year", "festival"),
    ("2024-09-07", "Vinayagar Chaturthi", "festival"),
    ("2024-10-20", "Diwali Shopping Season Start", "shopping"),
    ("2024-10-31", "Diwali", "festival"),
    ("2024-12-15", "Margazhi Music Season", "cultural"),
    ("2024-12-25", "Christmas Shopping", "shopping"),
]
events_df = pd.DataFrame(events_data, columns=["date", "event_name", "event_type"])
events_df["date"] = pd.to_datetime(events_df["date"])
events_df.to_csv("events.csv", index=False)
print(f"events.csv -> {events_df.shape}")

# ---------------------------------------------------------
# 5. ALIGN TIMEFRAMES
# Ensure every product has a row for every date in the full range (no gaps)
# ---------------------------------------------------------
full_dates = pd.date_range(sales_df['date'].min(), sales_df['date'].max(), freq="D")

aligned_parts = []
for product in sales_df['product_id'].unique():
    subset = sales_df[sales_df['product_id'] == product].set_index('date')
    subset = subset.reindex(full_dates)
    subset['product_id'] = product
    subset['units_sold'] = subset['units_sold'].fillna(0)  # no record = 0 sold
    subset = subset.reset_index().rename(columns={'index': 'date'})
    aligned_parts.append(subset)

sales_df = pd.concat(aligned_parts, ignore_index=True)
print(f"sales.csv (aligned) -> {sales_df.shape}")

# ---------------------------------------------------------
# 6. MERGE EVERYTHING
# ---------------------------------------------------------
df = sales_df.merge(weather_df, on="date", how="left")
df = df.merge(holidays_df, on="date", how="left")
df = df.merge(events_df, on="date", how="left")

# Interpolate any weather gaps (align timeframe step can introduce none here,
# but kept for robustness if real API data has missing days)
df[["temp_max", "temp_min", "precipitation"]] = df[["temp_max", "temp_min", "precipitation"]].interpolate()

df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
df["has_event"] = df["event_name"].notna().astype(int)
df["holiday_name"] = df["holiday_name"].fillna("None")
df["event_name"] = df["event_name"].fillna("None")
df["event_type"] = df["event_type"].fillna("None")

# Calendar features
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

# Lag & rolling features (per product)
df = df.sort_values(["product_id", "date"]).reset_index(drop=True)
df["lag_1"] = df.groupby("product_id")["units_sold"].shift(1)
df["lag_7"] = df.groupby("product_id")["units_sold"].shift(7)
df["rolling_mean_7"] = df.groupby("product_id")["units_sold"].transform(
    lambda x: x.rolling(7, min_periods=1).mean()
)

# Drop rows with NaN from lag features (first 7 days per product)
df_clean = df.dropna().reset_index(drop=True)

df_clean.to_csv("merged_dataset.csv", index=False)
print(f"\nmerged_dataset.csv -> {df_clean.shape}")
print("\nColumns:", list(df_clean.columns))
print("\nSample rows:")
print(df_clean.head())

# ---------------------------------------------------------
# 7. NORMALIZE NUMERIC FEATURES (separate file - keep raw version too)
# units_sold (target) is NOT scaled, so predictions stay interpretable
# ---------------------------------------------------------
from sklearn.preprocessing import MinMaxScaler
import joblib

numeric_cols = ['temp_max', 'temp_min', 'precipitation', 'lag_1', 'lag_7', 'rolling_mean_7']

scaler = MinMaxScaler()
df_normalized = df_clean.copy()
df_normalized[numeric_cols] = scaler.fit_transform(df_normalized[numeric_cols])

df_normalized.to_csv("merged_dataset_normalized.csv", index=False)
joblib.dump(scaler, "scaler.pkl")
print(f"\nmerged_dataset_normalized.csv -> {df_normalized.shape}")
print("Scaler saved to scaler.pkl (use this to transform new/test data identically)")
