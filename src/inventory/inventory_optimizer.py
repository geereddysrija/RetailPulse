"""
RetailPulse – Inventory Optimization
Reorder point & quantity recommendations based on forecasted demand
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

SAFETY_STOCK_Z = 1.645  # 95% service level


def compute_demand_stats(sales_path="data/raw/sales.csv", products_path="data/raw/products.csv") -> pd.DataFrame:
    """Compute per-product demand stats from historical sales."""
    sales = pd.read_csv(sales_path, parse_dates=["sale_date"])
    products = pd.read_csv(products_path)
    inventory = pd.read_csv("data/raw/inventory.csv")

    # Daily demand per product
    daily_demand = (
        sales.groupby(["product_id", "sale_date"])
        .agg(units=("quantity", "sum"))
        .reset_index()
    )

    demand_stats = (
        daily_demand.groupby("product_id")
        .agg(
            avg_daily_demand=("units", "mean"),
            std_daily_demand=("units", "std"),
            days_with_sales=("units", "count"),
        )
        .reset_index()
    )
    demand_stats["std_daily_demand"] = demand_stats["std_daily_demand"].fillna(0)
    demand_stats = demand_stats.merge(products, on="product_id", how="left")
    demand_stats = demand_stats.merge(
        inventory[["product_id", "current_stock", "supplier_lead_days"]], on="product_id", how="left"
    )
    demand_stats["supplier_lead_days"] = demand_stats["supplier_lead_days"].fillna(7)
    demand_stats["current_stock"] = demand_stats["current_stock"].fillna(50)
    return demand_stats


def compute_reorder_recommendations(demand_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Compute:
    - Safety stock = Z * std_demand * sqrt(lead_time)
    - Reorder point = avg_demand * lead_time + safety_stock
    - EOQ = sqrt(2 * D * S / H)  where D=annual demand, S=order cost(est), H=holding cost(est)
    """
    logger.info("Computing inventory recommendations...")
    df = demand_stats.copy()

    # Estimated order & holding costs
    df["order_cost"] = df["unit_price"] * 0.1  # 10% of unit price
    df["holding_cost_rate"] = 0.25  # 25% annual holding cost rate
    df["annual_demand"] = df["avg_daily_demand"] * 365

    # Safety stock
    df["safety_stock"] = np.ceil(
        SAFETY_STOCK_Z * df["std_daily_demand"] * np.sqrt(df["supplier_lead_days"].fillna(7))
    ).astype(int)

    # Reorder point
    df["reorder_point_calc"] = np.ceil(
        df["avg_daily_demand"] * df["supplier_lead_days"].fillna(7) + df["safety_stock"]
    ).astype(int)

    # Economic Order Quantity
    df["eoq"] = np.ceil(
        np.sqrt(
            2 * df["annual_demand"] * df["order_cost"]
            / (df["unit_price"] * df["holding_cost_rate"])
        )
    ).astype(int)
    df["eoq"] = df["eoq"].clip(lower=1)

    # Inventory status
    df["stock_status"] = "OK"
    df.loc[df["current_stock"] <= df["safety_stock"], "stock_status"] = "CRITICAL"
    df.loc[
        (df["current_stock"] > df["safety_stock"]) & (df["current_stock"] <= df["reorder_point_calc"]),
        "stock_status",
    ] = "REORDER"
    df.loc[df["current_stock"] > df["max_stock"] * 0.85, "stock_status"] = "OVERSTOCK"

    # Recommended order quantity
    df["order_qty"] = 0
    reorder_mask = df["stock_status"].isin(["REORDER", "CRITICAL"])
    df.loc[reorder_mask, "order_qty"] = (df.loc[reorder_mask, "eoq"]).astype(int)

    # Days of stock remaining
    df["days_of_stock"] = np.where(
        df["avg_daily_demand"] > 0,
        np.floor(df["current_stock"] / df["avg_daily_demand"].clip(lower=0.01)),
        999,
    ).astype(int)

    # Potential revenue at risk (stockout)
    df["revenue_at_risk"] = np.where(
        df["stock_status"] == "CRITICAL",
        df["avg_daily_demand"] * df["unit_price"] * df["supplier_lead_days"].fillna(7),
        0,
    ).round(2)

    summary_cols = [
        "product_id", "product_name", "category", "unit_price",
        "current_stock", "avg_daily_demand", "std_daily_demand",
        "safety_stock", "reorder_point_calc", "eoq", "order_qty",
        "stock_status", "days_of_stock", "revenue_at_risk",
        "supplier_lead_days", "max_stock",
    ]
    result = df[summary_cols].round(2)

    status_counts = result["stock_status"].value_counts()
    logger.info(f"Inventory Status: {status_counts.to_dict()}")
    logger.info(f"Total revenue at risk: ₹{result['revenue_at_risk'].sum():,.0f}")

    result.to_csv(PROCESSED / "inventory_recommendations.csv", index=False)
    logger.info("✅ Inventory recommendations → data/processed/inventory_recommendations.csv")
    return result


def run_inventory():
    logger.info("=== Inventory Optimization Starting ===")
    demand_stats = compute_demand_stats()
    result = compute_reorder_recommendations(demand_stats)
    logger.info("=== Inventory Optimization Complete ===")
    return result


if __name__ == "__main__":
    run_inventory()
