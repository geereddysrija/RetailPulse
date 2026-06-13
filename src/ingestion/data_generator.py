"""
RetailPulse – Data Ingestion & Synthetic Data Generator
Generates realistic retail data: sales, customers, inventory
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
sys.path.append(str(Path(__file__).resolve().parents[2]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

RAW_PATH = Path("data/raw")
RAW_PATH.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

CATEGORIES = ["Electronics", "Clothing", "Food", "Home & Garden", "Sports", "Beauty"]
REGIONS = ["North", "South", "East", "West", "Central"]
PAYMENT_METHODS = ["Credit Card", "Debit Card", "Cash", "UPI", "Wallet"]

def generate_customers(n: int = 2000) -> pd.DataFrame:
    logger.info(f"Generating {n} customers...")
    customer_ids = [f"CUST{str(i).zfill(5)}" for i in range(1, n + 1)]
    signup_dates = pd.to_datetime("2021-01-01") + pd.to_timedelta(
        np.random.randint(0, 365 * 3, n), unit="D"
    )
    df = pd.DataFrame({
        "customer_id": customer_ids,
        "signup_date": signup_dates,
        "age": np.random.randint(18, 70, n),
        "gender": np.random.choice(["M", "F", "Other"], n, p=[0.48, 0.48, 0.04]),
        "region": np.random.choice(REGIONS, n),
        "preferred_category": np.random.choice(CATEGORIES, n),
        "email_opt_in": np.random.choice([True, False], n, p=[0.7, 0.3]),
        "loyalty_tier": np.random.choice(["Bronze", "Silver", "Gold", "Platinum"], n, p=[0.5, 0.3, 0.15, 0.05]),
    })
    return df


def generate_products(n: int = 200) -> pd.DataFrame:
    logger.info(f"Generating {n} products...")
    product_ids = [f"PROD{str(i).zfill(4)}" for i in range(1, n + 1)]
    categories = np.random.choice(CATEGORIES, n)
    base_prices = {
        "Electronics": (500, 50000),
        "Clothing": (200, 5000),
        "Food": (20, 500),
        "Home & Garden": (100, 10000),
        "Sports": (300, 15000),
        "Beauty": (100, 3000),
    }
    prices = [np.random.uniform(*base_prices[c]) for c in categories]
    df = pd.DataFrame({
        "product_id": product_ids,
        "product_name": [f"{c} Item {i}" for i, c in enumerate(categories, 1)],
        "category": categories,
        "unit_price": np.round(prices, 2),
        "cost_price": np.round([p * np.random.uniform(0.3, 0.6) for p in prices], 2),
        "reorder_point": np.random.randint(10, 100, n),
        "max_stock": np.random.randint(200, 1000, n),
    })
    return df


def generate_sales(customers: pd.DataFrame, products: pd.DataFrame, n: int = 100000) -> pd.DataFrame:
    logger.info(f"Generating {n} sales transactions...")

    # Date range with seasonality
    start = pd.Timestamp("2022-01-01")
    end = pd.Timestamp("2024-12-31")
    days = (end - start).days

    # Weighted dates for seasonality (peaks at Nov-Dec)
    dates_index = pd.date_range(start, end)
    days = len(dates_index)
    date_weights = np.ones(days)
    for i, d in enumerate(dates_index):
        # Weekend boost
        if d.weekday() >= 5:
            date_weights[i] *= 1.4
        # Festival/holiday season boost (Oct-Dec)
        if d.month in [10, 11, 12]:
            date_weights[i] *= 1.8
        # Diwali approximate boost
        if d.month == 10 and 15 <= d.day <= 25:
            date_weights[i] *= 2.5
    date_weights /= date_weights.sum()

    sale_dates = np.random.choice(dates_index, size=n, p=date_weights)

    df = pd.DataFrame({
        "transaction_id": [f"TXN{str(i).zfill(8)}" for i in range(1, n + 1)],
        "customer_id": np.random.choice(customers["customer_id"], n),
        "product_id": np.random.choice(products["product_id"], n),
        "sale_date": sale_dates,
        "quantity": np.random.randint(1, 10, n),
        "discount_pct": np.random.choice([0, 5, 10, 15, 20, 25, 30], n, p=[0.4, 0.15, 0.15, 0.1, 0.1, 0.05, 0.05]),
        "payment_method": np.random.choice(PAYMENT_METHODS, n),
        "store_region": np.random.choice(REGIONS, n),
        "return_flag": np.random.choice([0, 1], n, p=[0.95, 0.05]),
    })

    # Merge price
    df = df.merge(products[["product_id", "unit_price"]], on="product_id")
    df["total_amount"] = np.round(
        df["quantity"] * df["unit_price"] * (1 - df["discount_pct"] / 100), 2
    )
    df.drop(columns=["unit_price"], inplace=True)
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    return df


def generate_inventory(products: pd.DataFrame) -> pd.DataFrame:
    logger.info("Generating inventory snapshot...")
    df = products[["product_id", "reorder_point", "max_stock"]].copy()
    df["current_stock"] = np.random.randint(0, df["max_stock"].max(), len(df))
    df["last_restocked"] = pd.to_datetime("2024-10-01") + pd.to_timedelta(
        np.random.randint(0, 90, len(df)), unit="D"
    )
    df["supplier_lead_days"] = np.random.randint(3, 14, len(df))
    return df


def run_ingestion():
    logger.info("=== RetailPulse Data Ingestion Starting ===")
    customers = generate_customers(2000)
    products = generate_products(200)
    sales = generate_sales(customers, products, 100000)
    inventory = generate_inventory(products)

    customers.to_csv(RAW_PATH / "customers.csv", index=False)
    products.to_csv(RAW_PATH / "products.csv", index=False)
    sales.to_csv(RAW_PATH / "sales.csv", index=False)
    inventory.to_csv(RAW_PATH / "inventory.csv", index=False)

    logger.info(f"✅ customers.csv  → {len(customers):,} rows")
    logger.info(f"✅ products.csv   → {len(products):,} rows")
    logger.info(f"✅ sales.csv      → {len(sales):,} rows")
    logger.info(f"✅ inventory.csv  → {len(inventory):,} rows")
    logger.info("=== Data Ingestion Complete ===")
    return customers, products, sales, inventory


if __name__ == "__main__":
    run_ingestion()
