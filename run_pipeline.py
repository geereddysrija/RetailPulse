"""
RetailPulse – Full Pipeline Runner
Run all modules in sequence: Ingest → Segment → Forecast → Churn → Inventory
"""

import sys
import time
import logging
from pathlib import Path

Path("logs").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/pipeline.log"),
    ]
)
logger = logging.getLogger(__name__)


def run_step(name: str, func, *args, **kwargs):
    logger.info(f"\n{'='*60}")
    logger.info(f"  STEP: {name}")
    logger.info(f"{'='*60}")
    t0 = time.time()
    try:
        result = func(*args, **kwargs)
        elapsed = time.time() - t0
        logger.info(f"✅ {name} completed in {elapsed:.1f}s")
        return result, True
    except Exception as e:
        elapsed = time.time() - t0
        logger.error(f"❌ {name} failed after {elapsed:.1f}s: {e}")
        import traceback
        traceback.print_exc()
        return None, False


def main():
    start = time.time()
    logger.info("\n" + "🚀 " * 20)
    logger.info("  RetailPulse – Full Pipeline Starting")
    logger.info("🚀 " * 20 + "\n")

    results = {}

    # Step 1: Data Ingestion
    from src.ingestion.data_generator import run_ingestion
    res, ok = run_step("Data Ingestion & Generation", run_ingestion)
    results["ingestion"] = ok
    if not ok:
        logger.error("Pipeline aborted: ingestion failed.")
        return

    # Step 2: Customer Segmentation
    from src.segmentation.rfm_segmentation import run_segmentation
    res, ok = run_step("Customer Segmentation (RFM + K-Means)", run_segmentation)
    results["segmentation"] = ok

    # Step 3: Demand Forecasting
    from src.forecasting.demand_forecast import run_forecasting
    res, ok = run_step("Demand Forecasting (Prophet)", run_forecasting)
    results["forecasting"] = ok

    # Step 4: Churn Prediction
    from src.churn.churn_prediction import run_churn
    res, ok = run_step("Churn Prediction (XGBoost)", run_churn)
    results["churn"] = ok

    # Step 5: Inventory Optimization
    from src.inventory.inventory_optimizer import run_inventory
    res, ok = run_step("Inventory Optimization", run_inventory)
    results["inventory"] = ok

    # Summary
    total = time.time() - start
    logger.info(f"\n{'='*60}")
    logger.info("  PIPELINE SUMMARY")
    logger.info(f"{'='*60}")
    for step, status in results.items():
        icon = "✅" if status else "❌"
        logger.info(f"  {icon}  {step}")
    logger.info(f"\n  Total time: {total:.1f}s")
    logger.info(f"{'='*60}\n")

    if all(results.values()):
        logger.info("🎉 All steps complete! Run the dashboard with:")
        logger.info("   streamlit run src/dashboard/app.py")
    else:
        logger.warning("⚠️  Some steps failed. Check logs above.")


if __name__ == "__main__":
    main()
