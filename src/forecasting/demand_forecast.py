"""
RetailPulse – Demand Forecasting
Prophet model for 30-day ahead sales forecasting
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import warnings
import joblib
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROCESSED = Path("data/processed")
MODELS = Path("models")
PROCESSED.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def prepare_daily_sales(sales_path="data/raw/sales.csv") -> pd.DataFrame:
    logger.info("Preparing daily sales time-series...")
    sales = pd.read_csv(sales_path, parse_dates=["sale_date"])
    daily = (
        sales.groupby("sale_date")
        .agg(total_sales=("total_amount", "sum"), units_sold=("quantity", "sum"))
        .reset_index()
        .rename(columns={"sale_date": "ds", "total_sales": "y"})
    )
    daily = daily.sort_values("ds").reset_index(drop=True)
    return daily


def run_prophet_forecast(daily: pd.DataFrame, forecast_days: int = 30):
    """Train Prophet model and return forecast."""
    try:
        from prophet import Prophet
        logger.info("Training Prophet model...")

        # Train/test split (last 30 days = test)
        split_date = daily["ds"].max() - pd.Timedelta(days=forecast_days)
        train = daily[daily["ds"] <= split_date].copy()
        test = daily[daily["ds"] > split_date].copy()

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10,
        )
        model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
        model.fit(train)

        # Predict on test period + future
        future = model.make_future_dataframe(periods=forecast_days + len(test))
        forecast = model.predict(future)

        # MAPE on test set
        test_forecast = forecast[forecast["ds"].isin(test["ds"])]
        if len(test_forecast) > 0 and len(test) > 0:
            merged = test.merge(test_forecast[["ds", "yhat"]], on="ds")
            mape = compute_mape(merged["y"].values, merged["yhat"].values)
            logger.info(f"Prophet MAPE on test set: {mape:.2f}%")
        else:
            mape = None

        joblib.dump(model, MODELS / "prophet_model.pkl")

        future_only = forecast[forecast["ds"] > daily["ds"].max()][
            ["ds", "yhat", "yhat_lower", "yhat_upper"]
        ].copy()

        logger.info(f"✅ Prophet forecast complete. Predicting {forecast_days} days ahead.")
        return forecast, future_only, mape, model

    except ImportError:
        logger.warning("Prophet not installed. Using simple trend forecast as fallback.")
        return _simple_trend_forecast(daily, forecast_days)


def _simple_trend_forecast(daily: pd.DataFrame, forecast_days: int):
    """Fallback: simple linear trend + weekly seasonality."""
    logger.info("Running fallback trend forecast...")
    last_date = daily["ds"].max()
    last_30 = daily.tail(30)
    avg_daily = last_30["y"].mean()
    std_daily = last_30["y"].std()

    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_days)
    yhat = avg_daily + np.random.normal(0, std_daily * 0.1, forecast_days)
    # Add weekend boost
    yhat = np.array([
        v * 1.3 if pd.Timestamp(d).weekday() >= 5 else v
        for v, d in zip(yhat, future_dates)
    ])

    future_only = pd.DataFrame({
        "ds": future_dates,
        "yhat": np.round(yhat, 2),
        "yhat_lower": np.round(yhat * 0.85, 2),
        "yhat_upper": np.round(yhat * 1.15, 2),
    })

    forecast = pd.concat([daily.rename(columns={"y": "yhat"}), future_only], ignore_index=True)
    return forecast, future_only, None, None


def run_category_forecasts(sales_path="data/raw/sales.csv", products_path="data/raw/products.csv"):
    """Forecast demand per product category."""
    logger.info("Running category-level forecasts...")
    sales = pd.read_csv(sales_path, parse_dates=["sale_date"])
    products = pd.read_csv(products_path)
    merged = sales.merge(products[["product_id", "category"]], on="product_id")

    category_forecasts = {}
    for cat in merged["category"].unique():
        cat_sales = (
            merged[merged["category"] == cat]
            .groupby("sale_date")
            .agg(y=("total_amount", "sum"))
            .reset_index()
            .rename(columns={"sale_date": "ds"})
        )
        _, future_only, mape, _ = run_prophet_forecast(cat_sales, forecast_days=30)
        category_forecasts[cat] = {
            "forecast": future_only,
            "mape": mape,
            "avg_daily": float(cat_sales["y"].tail(30).mean()),
        }
        logger.info(f"  {cat}: avg_daily=₹{category_forecasts[cat]['avg_daily']:,.0f}")

    return category_forecasts


def run_forecasting():
    logger.info("=== Demand Forecasting Starting ===")
    daily = prepare_daily_sales()
    forecast, future_only, mape, model = run_prophet_forecast(daily)
    future_only.to_csv(PROCESSED / "demand_forecast.csv", index=False)
    daily.to_csv(PROCESSED / "daily_sales.csv", index=False)
    logger.info("✅ Demand forecast saved → data/processed/demand_forecast.csv")
    logger.info("=== Forecasting Complete ===")
    return forecast, future_only, mape


if __name__ == "__main__":
    run_forecasting()
