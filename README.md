# 📦 Smart Inventory Demand Predictor for Small Businesses

An intelligent demand forecasting system that helps small local shop owners predict product demand and optimize inventory levels using machine learning.

## 🎯 Objective

To assist small business owners in forecasting product demand by leveraging historical sales data, weather patterns, local events, and holidays — reducing stockouts and minimizing overstocking.

## 🚀 Live Demo

👉 [View Live Dashboard](https://smart-inventory-predictor-amnxwwp8fzomj2wsmltiee.streamlit.app)

## 📁 Project Structure

```
smart-inventory-predictor/
├── generate_data.py              # Phase 1: Data collection & preparation
├── merged_dataset.csv            # Cleaned merged dataset (sales + weather + holidays + events)
├── merged_dataset_normalized.csv # Normalized version for ML models
├── Phase2_EDA.ipynb              # Phase 2: Exploratory Data Analysis
├── Phase3_Modeling.ipynb         # Phase 3: Model training (XGBoost + Prophet)
├── Phase4_Forecasting.ipynb      # Phase 4: Forecasting & scenario analysis
├── dashboard.py                  # Phase 5: Streamlit dashboard
├── xgb_model_P001.pkl            # Trained XGBoost model - Rice
├── xgb_model_P002.pkl            # Trained XGBoost model - Cooking Oil
├── xgb_model_P003.pkl            # Trained XGBoost model - Milk
├── xgb_model_P004.pkl            # Trained XGBoost model - Soap
├── xgb_model_P005.pkl            # Trained XGBoost model - Biscuits
├── forecast_output.csv           # 14-day demand forecasts
├── inventory_alerts.csv          # Stockout/overstock alerts
├── sales.csv                     # Synthetic sales data
├── weather.csv                   # Synthetic Chennai weather data
├── holidays.csv                  # Indian public holidays
├── events.csv                    # Chennai local events
└── requirements.txt              # Python dependencies
```

## 🔧 Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.14 |
| Data Processing | Pandas, NumPy |
| Machine Learning | XGBoost, Prophet, Scikit-learn |
| Visualization | Plotly, Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Deployment | Streamlit Community Cloud |

## 📊 Project Phases

### Phase 1 — Data Collection & Preparation
- Generated synthetic sales data for 5 grocery products (Rice, Cooking Oil, Milk, Soap, Biscuits) over 2 years (2023–2024)
- Integrated Chennai weather data (temperature, precipitation)
- Added real Indian holidays using the `holidays` library
- Manually curated Chennai local events (Pongal, Diwali, Tamil New Year, Margazhi season)
- Engineered features: lag_1, lag_7, rolling_mean_7, day_of_week, month, is_weekend
- Handled missing values, normalized features, aligned timeframes

### Phase 2 — Exploratory Data Analysis
- Sales trend analysis over time
- Seasonality detection (weekly and monthly patterns)
- Holiday and event impact analysis
- Weather correlation heatmap
- IQR-based outlier detection

### Phase 3 — Model Development & Validation
- Baseline: Naive forecast (lag_1)
- Prophet model with weather/holiday/event regressors
- XGBoost with engineered features
- Time-based train/test split (last 30 days as test)
- 5-fold rolling cross-validation

**Results for P001 (Rice):**
| Model | MAE | RMSE |
|-------|-----|------|
| Baseline | 7.83 | 10.54 |
| Prophet | 4.30 | 5.52 |
| XGBoost | 3.51 | 4.52 |

### Phase 4 — Forecasting & Scenario Analysis
- Iterative multi-day forecasting (lag features updated per prediction)
- Safety stock calculation (Z=1.65, ~95% service level)
- Stockout and overstock alert system
- What-if scenario analysis (heatwave, festival events, promotions)

### Phase 5 — Dashboard
- Product selector and forecast horizon slider
- Current stock input with alert status
- Interactive Plotly chart (historical vs forecasted demand)
- What-if scenario controls (temperature override, event day marking)
- All-products summary table

### Phase 6 — Deployment
- Deployed on Streamlit Community Cloud
- Accessible via public URL

## 🛠️ Run Locally

```bash
# Clone the repo
git clone https://github.com/Megha2407/smart-inventory-predictor.git
cd smart-inventory-predictor

# Install dependencies
pip install -r requirements.txt

# Run dashboard
streamlit run dashboard.py
```

## 📦 Products Covered

| ID | Product |
|----|---------|
| P001 | Rice (10kg) |
| P002 | Cooking Oil (1L) |
| P003 | Milk (1L) |
| P004 | Soap |
| P005 | Biscuits |

## 👩‍💻 Author

**Megha** — College ML Project  
GitHub: [@Megha2407](https://github.com/Megha2407)
