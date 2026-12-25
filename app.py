
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import timedelta

# Page configuration
st.set_page_config(
    page_title="Inventory Intelligence",
    page_icon="📦",
    layout="wide"
)

# Load files
@st.cache_data
def load_data():
    return pd.read_csv(
        "data/sales_data.csv",
        parse_dates=["Date"]
    )

@st.cache_resource
def load_model():
    return joblib.load("models/demand_model.pkl")

@st.cache_resource
def load_metrics():
    return joblib.load("models/metrics.pkl")

df = load_data()
model = load_model()
metrics = load_metrics()

# Application heading
st.title("📦 Inventory Demand Forecasting System")

st.markdown(
    "Predict future product demand and optimize stock levels."
)

st.divider()

# Sidebar
st.sidebar.header("Forecast Settings")

product_options = (
    df[["ProductID", "ProductName"]]
    .drop_duplicates()
    .sort_values("ProductName")
)

selected_name = st.sidebar.selectbox(
    "Select Product",
    product_options["ProductName"].tolist()
)

product = product_options[
    product_options["ProductName"] == selected_name
].iloc[0]

product_id = product["ProductID"]

forecast_days = st.sidebar.slider(
    "Forecast Period (Days)",
    min_value=7,
    max_value=60,
    value=30
)

current_stock = st.sidebar.number_input(
    "Current Available Stock",
    min_value=0,
    value=50,
    step=1
)

# Product information
product_sales = df[
    df["ProductID"] == product_id
].copy()

category = product_sales["Category"].iloc[0]

average_price = product_sales["UnitPrice"].mean()

# Forecast dates
last_date = df["Date"].max()

forecast_dates = pd.date_range(
    start=last_date + timedelta(days=1),
    periods=forecast_days,
    freq="D"
)

# Prepare future features
future = pd.DataFrame({
    "ProductID": product_id,
    "Category": category,
    "UnitPrice": average_price,
    "Promotion": 0,
    "Month": forecast_dates.month,
    "Weekday": forecast_dates.weekday,
    "IsWeekend": (
        forecast_dates.weekday >= 5
    ).astype(int),
    "DaySin": np.sin(
        2 * np.pi * forecast_dates.dayofyear / 365.25
    ),
    "DayCos": np.cos(
        2 * np.pi * forecast_dates.dayofyear / 365.25
    )
})

# Prediction
predictions = model.predict(future)

predictions = np.maximum(
    0, predictions
)

forecast = pd.DataFrame({
    "Date": forecast_dates,
    "Predicted Demand": predictions
})


# ==================================
# STOCK ALERT & REORDER SYSTEM
# ==================================

# Forecast calculations
total_demand = int(np.ceil(predictions.sum()))

average_demand = round(
    predictions.mean(), 2
)

# Safety stock assumption: 20% of forecast
safety_stock = int(
    np.ceil(total_demand * 0.20)
)

# Target stock
target_stock = total_demand + safety_stock

# Reorder quantity
reorder_quantity = max(
    0,
    target_stock - current_stock
)

# Critical stock threshold
critical_threshold = max(
    1,
    int(np.ceil(safety_stock * 0.50))
)

# Stock status
if current_stock == 0:
    stock_status = "OUT OF STOCK"
    alert_type = "critical"

elif current_stock <= critical_threshold:
    stock_status = "CRITICAL"
    alert_type = "critical"

elif current_stock < target_stock:
    stock_status = "LOW STOCK"
    alert_type = "warning"

else:
    stock_status = "SUFFICIENT"
    alert_type = "success"


# ==================================
# ALERT NOTIFICATIONS
# ==================================

st.divider()

st.header("🔔 Inventory Alert Center")

if alert_type == "critical":

    st.error(
        f"🚨 CRITICAL ALERT: {selected_name} "
        f"has only {current_stock} units available. "
        f"Immediate reorder of {reorder_quantity} "
        "units is recommended."
    )

elif alert_type == "warning":

    st.warning(
        f"⚠️ LOW STOCK ALERT: {selected_name} "
        f"needs replenishment. "
        f"Recommended reorder: {reorder_quantity} units."
    )

else:

    st.success(
        f"✅ STOCK HEALTHY: {selected_name} "
        "has sufficient stock for the forecast period."
    )


# ==================================
# STOCK STATUS DASHBOARD
# ==================================

st.subheader("Stock Health Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Current Stock",
    f"{current_stock} units"
)

col2.metric(
    "Forecast Demand",
    f"{total_demand} units"
)

col3.metric(
    "Target Stock",
    f"{target_stock} units"
)

col4.metric(
    "Reorder Quantity",
    f"{reorder_quantity} units"
)

st.write("Stock Status:", stock_status)


# ==================================
# AUTOMATIC REORDER REMINDER
# ==================================

st.subheader("📦 Reorder Recommendation")

if reorder_quantity > 0:

    st.info(
        f"Reorder reminder: Purchase {reorder_quantity} "
        f"units of {selected_name}."
    )

    st.write("Product:", selected_name)
    st.write("Product ID:", product_id)
    st.write("Current stock:", current_stock)
    st.write("Forecast demand:", total_demand)
    st.write("Safety stock:", safety_stock)
    st.write("Recommended purchase:", reorder_quantity)

else:

    st.success(
        "No reorder required at this time."
    )


# ==================================
# STOCK COVERAGE WARNING
# ==================================

st.subheader("Stock Coverage Analysis")

if average_demand > 0:

    stock_cover_days = (
        current_stock / average_demand
    )

    st.metric(
        "Estimated Stock Coverage",
        f"{stock_cover_days:.1f} days"
    )

    if stock_cover_days < forecast_days:

        st.warning(
            f"Current stock may last only "
            f"{stock_cover_days:.1f} days, "
            f"compared with the {forecast_days}-day "
            "forecast period."
        )

    else:

        st.success(
            "Current stock covers the forecast period "
            "based on average predicted demand."
        )


# ==================================
# DOWNLOAD REORDER REPORT
# ==================================

st.subheader("📄 Reorder Report")

reorder_report = pd.DataFrame([{
    "ProductID": product_id,
    "ProductName": selected_name,
    "CurrentStock": current_stock,
    "ForecastDemand": total_demand,
    "SafetyStock": safety_stock,
    "TargetStock": target_stock,
    "ReorderQuantity": reorder_quantity,
    "StockStatus": stock_status
}])

st.dataframe(
    reorder_report,
    use_container_width=True
)

st.download_button(
    label="Download Reorder Report",
    data=reorder_report.to_csv(index=False).encode("utf-8"),
    file_name="inventory_reorder_report.csv",
    mime="text/csv"
)

average_demand = round(
    predictions.mean(), 2
)

safety_stock = int(
    np.ceil(total_demand * 0.20)
)

recommended_stock = (
    total_demand + safety_stock
)

reorder_quantity = max(
    0,
    recommended_stock - current_stock
)

# KPI section
st.subheader("Inventory Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Forecast Demand",
    f"{total_demand} units"
)

c2.metric(
    "Daily Average",
    f"{average_demand} units"
)

c3.metric(
    "Current Stock",
    f"{current_stock} units"
)

c4.metric(
    "Recommended Reorder",
    f"{reorder_quantity} units"
)

st.divider()

# Forecast chart
st.subheader("Future Demand Prediction")

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(
    forecast["Date"],
    forecast["Predicted Demand"],
    marker="o",
    linewidth=2,
    label="Predicted Demand"
)

ax.set_xlabel("Date")
ax.set_ylabel("Predicted Units")
ax.set_title(
    f"{selected_name} - Demand Forecast"
)

ax.legend()
ax.grid(alpha=0.3)

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# Stock recommendation
st.subheader("Stock Optimization")

if current_stock == 0:
    st.error("This product is currently out of stock!")

elif reorder_quantity > 0:
    st.warning(
        f"Reorder {reorder_quantity} units "
        "to cover forecast demand and safety stock."
    )

else:
    st.success(
        "Current stock is sufficient for "
        "the selected forecast period."
    )

st.write(
    f"Forecast demand: {total_demand} units"
)

st.write(
    f"Safety stock: {safety_stock} units"
)

st.write(
    f"Target stock: {recommended_stock} units"
)

# Model evaluation
st.divider()

st.subheader("Machine Learning Model Performance")

m1, m2, m3 = st.columns(3)

m1.metric("MAE", round(metrics["MAE"], 2))
m2.metric("RMSE", round(metrics["RMSE"], 2))
m3.metric("R² Score", round(metrics["R2"], 3))

# Historical sales
st.divider()

st.subheader("Historical Sales Analysis")

historical = (
    product_sales
    .groupby("Date")["UnitsSold"]
    .sum()
    .reset_index()
)

fig2, ax2 = plt.subplots(figsize=(12, 4))

ax2.plot(
    historical["Date"],
    historical["UnitsSold"],
    label="Actual Sales"
)

ax2.set_xlabel("Date")
ax2.set_ylabel("Units Sold")
ax2.set_title("Historical Product Sales")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()

st.pyplot(fig2)
plt.close(fig2)

# Forecast table
st.subheader("Forecast Details")

st.dataframe(
    forecast,
    use_container_width=True
)

# Download forecast
csv = forecast.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "Download Forecast CSV",
    data=csv,
    file_name="demand_forecast.csv",
    mime="text/csv"
)

st.caption(
    "Inventory Intelligence | Python and Machine Learning"
)
