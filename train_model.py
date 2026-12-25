
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Create model directory
Path("models").mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv("data/sales_data.csv")

# Convert date
df["Date"] = pd.to_datetime(df["Date"])

# Data cleaning
df.drop_duplicates(inplace=True)

df.dropna(
    subset=[
        "Date", "ProductID", "UnitsSold"
    ],
    inplace=True
)

# Feature engineering
df["Day"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["Year"] = df["Date"].dt.year

df["Weekday"] = df["Date"].dt.weekday

df["DayOfYear"] = df["Date"].dt.dayofyear

df["IsWeekend"] = (
    df["Weekday"] >= 5
).astype(int)

df["DaySin"] = np.sin(
    2 * np.pi * df["DayOfYear"] / 365.25
)

df["DayCos"] = np.cos(
    2 * np.pi * df["DayOfYear"] / 365.25
)

# Select input features
features = [
    "ProductID",
    "Category",
    "UnitPrice",
    "Promotion",
    "Month",
    "Weekday",
    "IsWeekend",
    "DaySin",
    "DayCos"
]

X = df[features]
y = df["UnitsSold"]

# Chronological train-test split
split_date = df["Date"].max() - pd.Timedelta(days=90)

train_mask = df["Date"] <= split_date
test_mask = df["Date"] > split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

# Preprocessing
categorical_features = [
    "ProductID",
    "Category"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "regressor",
        RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    )
])

# Train
model.fit(X_train, y_train)

# Test
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(
    y_test, predictions
)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(
    y_test, predictions
)

print("\nMODEL PERFORMANCE")
print("-----------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))

# Save model
joblib.dump(model, "models/demand_model.pkl")

# Save evaluation metrics
joblib.dump(
    {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    },
    "models/metrics.pkl"
)

print("\nModel trained and saved successfully!")
