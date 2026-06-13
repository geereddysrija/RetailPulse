"""
RetailPulse – Customer Segmentation
RFM Analysis + K-Means Clustering
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROCESSED = Path("data/processed")
MODELS = Path("models")
PROCESSED.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

SEGMENT_LABELS = {
    0: "Champions",
    1: "Loyal Customers",
    2: "Potential Loyalists",
    3: "At Risk",
    4: "Hibernating",
    5: "Lost",
}

SEGMENT_COLORS = {
    "Champions": "#2ecc71",
    "Loyal Customers": "#3498db",
    "Potential Loyalists": "#9b59b6",
    "At Risk": "#e67e22",
    "Hibernating": "#e74c3c",
    "Lost": "#95a5a6",
}


def compute_rfm(sales: pd.DataFrame, reference_date=None) -> pd.DataFrame:
    logger.info("Computing RFM scores...")
    if reference_date is None:
        reference_date = sales["sale_date"].max() + pd.Timedelta(days=1)

    rfm = sales.groupby("customer_id").agg(
        recency=("sale_date", lambda x: (reference_date - x.max()).days),
        frequency=("transaction_id", "nunique"),
        monetary=("total_amount", "sum"),
    ).reset_index()

    # Score 1-5 (5 is best)
    rfm["R_score"] = pd.qcut(rfm["recency"], 5, labels=[5, 4, 3, 2, 1])
    rfm["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    rfm["M_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])

    rfm["RFM_score"] = (
        rfm["R_score"].astype(int)
        + rfm["F_score"].astype(int)
        + rfm["M_score"].astype(int)
    )
    return rfm


def find_optimal_k(X_scaled: np.ndarray, k_range=range(3, 10)) -> int:
    silhouette_scores = []
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        silhouette_scores.append(silhouette_score(X_scaled, labels))
        inertias.append(km.inertia_)
    best_k = list(k_range)[np.argmax(silhouette_scores)]
    logger.info(f"Optimal K = {best_k} (silhouette = {max(silhouette_scores):.3f})")
    return best_k


def run_segmentation(sales_path="data/raw/sales.csv", customers_path="data/raw/customers.csv"):
    logger.info("=== Customer Segmentation Starting ===")

    sales = pd.read_csv(sales_path, parse_dates=["sale_date"])
    customers = pd.read_csv(customers_path, parse_dates=["signup_date"])

    rfm = compute_rfm(sales)

    features = ["recency", "frequency", "monetary"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[features])

    optimal_k = find_optimal_k(X_scaled)
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    rfm["cluster"] = kmeans.fit_predict(X_scaled)

    # Map clusters to business labels based on RFM score
    cluster_rfm_mean = rfm.groupby("cluster")["RFM_score"].mean().sort_values(ascending=False)
    label_map = {}
    available_labels = list(SEGMENT_LABELS.values())[:optimal_k]
    for i, (cluster_id, _) in enumerate(cluster_rfm_mean.items()):
        label_map[cluster_id] = available_labels[i] if i < len(available_labels) else f"Segment {i}"
    rfm["segment"] = rfm["cluster"].map(label_map)

    # Merge with customers
    result = rfm.merge(customers[["customer_id", "region", "loyalty_tier", "age"]], on="customer_id", how="left")

    result.to_csv(PROCESSED / "customer_segments.csv", index=False)
    joblib.dump(kmeans, MODELS / "kmeans_segmentation.pkl")
    joblib.dump(scaler, MODELS / "segmentation_scaler.pkl")

    # Summary stats
    summary = result.groupby("segment").agg(
        count=("customer_id", "count"),
        avg_recency=("recency", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
        avg_rfm=("RFM_score", "mean"),
    ).round(2).reset_index()

    logger.info(f"\n{summary.to_string(index=False)}")
    logger.info(f"✅ Segmentation saved → data/processed/customer_segments.csv")
    logger.info("=== Segmentation Complete ===")
    return result, summary


if __name__ == "__main__":
    run_segmentation()
