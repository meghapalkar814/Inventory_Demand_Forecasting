
import pandas as pd
import numpy as np
from pathlib import Path

# Reproducible random data
np.random.seed(42)

# Create data directory
Path("data").mkdir(exist_ok=True)

# Product information
products = [
    ("P001", "Wireless Mouse", "Electronics", 599, 12),
    ("P002", "Keyboard", "Electronics", 899, 10),
    ("P003", "Headphones", "Electronics", 1499, 8),
    ("P004", "USB Hub", "Electronics", 499, 15),
    ("P005", "Notebook", "Stationery", 80, 35),
    ("P006", "Pen Pack", "Stationery", 120, 30),
    ("P007", "Water Bottle", "Home", 299, 20),
    ("P008", "Storage Box", "Home", 450, 14),
    ("P009", "Phone Case", "Accessories", 250, 25),
    ("P010", "Charging Cable", "Accessories", 199, 30),
    ("P011", "Laptop Stand", "Electronics", 799, 9),
    ("P012", "Backpack", "Accessories", 1199, 7)
]

dates = pd.date_range(
    start="2024-01-01",
    end="2025-12-31",
    freq="D"
)

rows = []

for product_id, name, category, price, base_demand in products:

    for date in dates:

        weekday_factor = (
            1.15 if date.weekday() < 5 else 0.85
        )

        seasonal_factor = (
            1 + 0.20 * np.sin(
                2 * np.pi * date.dayofyear / 365.25
            )
        )

        promotion = np.random.choice(
            [0, 1],
            p=[0.85, 0.15]
        )

        promotion_factor = 1.35 if promotion else 1

        expected_demand = (
            base_demand
            * weekday_factor
            * seasonal_factor
            * promotion_factor
        )

        units_sold = np.random.poisson(
            max(expected_demand, 0.1)
        )

        rows.append([
            date,
            product_id,
            name,
            category,
            price,
            promotion,
            units_sold
        ])

df = pd.DataFrame(
    rows,
    columns=[
        "Date",
        "ProductID",
        "ProductName",
        "Category",
        "UnitPrice",
        "Promotion",
        "UnitsSold"
    ]
)

df.to_csv("data/sales_data.csv", index=False)

print("Dataset created successfully!")
print("Total records:", len(df))
print(df.head())
