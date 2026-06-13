"""
RetailPulse – Churn Prediction
XGBoost classifier with SHAP explainability
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, classification_report, precision_score,
    recall_score, f1_score, confusion_matrix
)
import xgboost as xgb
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

CHURN_THRESHOLD_DAYS = 180


def build_churn_features(
    sales_path="data/raw/sales.csv",
    customers_path="data/raw/customers.csv",
) -> pd.DataFrame:
    logger.info("Building churn features...")
    sales = pd.read_csv(sales_path, parse_dates=["sale_date"])
    customers = pd.read_csv(customers_path, parse_dates=["signup_date"])

    ref_date = sales["sale_date"].max()
    # Use 6-month lookback window for realistic churn detection
    cutoff = ref_date - pd.Timedelta(days=CHURN_THRESHOLD_DAYS)
    # Shift ref_date forward to create more churn examples
    analysis_ref = ref_date + pd.Timedelta(days=120)

    # RFM features
    rfm = sales.groupby("customer_id").agg(
        last_purchase=("sale_date", "max"),
        first_purchase=("sale_date", "min"),
        total_orders=("transaction_id", "nunique"),
        total_spent=("total_amount", "sum"),
        avg_order_value=("total_amount", "mean"),
        total_items=("quantity", "sum"),
        unique_products=("product_id", "nunique"),
        unique_categories=("store_region", "nunique"),
        avg_discount=("discount_pct", "mean"),
        return_rate=("return_flag", "mean"),
    ).reset_index()

    rfm["recency_days"] = (analysis_ref - rfm["last_purchase"]).dt.days
    rfm["tenure_days"] = (rfm["last_purchase"] - rfm["first_purchase"]).dt.days
    rfm["purchase_frequency"] = rfm["total_orders"] / (rfm["tenure_days"].clip(lower=1) / 30)

    # Churn label: no purchase in last CHURN_THRESHOLD_DAYS days (relative to analysis_ref)
    rfm["churned"] = (rfm["last_purchase"] < (analysis_ref - pd.Timedelta(days=CHURN_THRESHOLD_DAYS))).astype(int)

    # Merge demographics
    customers["tenure_signup_days"] = (analysis_ref - customers["signup_date"]).dt.days
    le = LabelEncoder()
    customers["gender_enc"] = le.fit_transform(customers["gender"].fillna("Unknown"))
    customers["region_enc"] = le.fit_transform(customers["region"].fillna("Unknown"))
    customers["loyalty_enc"] = le.fit_transform(customers["loyalty_tier"].fillna("Bronze"))

    features = rfm.merge(
        customers[["customer_id", "age", "gender_enc", "region_enc",
                   "loyalty_enc", "email_opt_in", "tenure_signup_days"]],
        on="customer_id", how="left"
    )
    features["email_opt_in"] = features["email_opt_in"].astype(int)
    features.fillna(0, inplace=True)

    logger.info(f"Churn rate: {features['churned'].mean():.1%}")
    return features


def train_churn_model(features: pd.DataFrame):
    logger.info("Training XGBoost churn model...")
    FEATURE_COLS = [
        "recency_days", "total_orders", "total_spent", "avg_order_value",
        "total_items", "unique_products", "avg_discount", "return_rate",
        "tenure_days", "purchase_frequency", "age", "gender_enc",
        "region_enc", "loyalty_enc", "email_opt_in", "tenure_signup_days",
    ]

    X = features[FEATURE_COLS]
    y = features["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric="auc",
        random_state=42,
        early_stopping_rounds=20,
        verbosity=0,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    auc = roc_auc_score(y_test, y_prob)
    # Precision on top 20% highest-risk
    top20_idx = np.argsort(y_prob)[::-1][:int(len(y_prob) * 0.2)]
    precision_top20 = y_test.iloc[top20_idx].mean()

    logger.info(f"AUC-ROC: {auc:.4f}")
    logger.info(f"Precision@Top20%: {precision_top20:.4f}")
    logger.info(f"\n{classification_report(y_test, y_pred)}")

    # Save predictions on full dataset
    features["churn_probability"] = model.predict_proba(X[FEATURE_COLS])[:, 1]
    features["churn_risk"] = pd.cut(
        features["churn_probability"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"]
    )

    result = features[["customer_id", "churn_probability", "churn_risk", "churned",
                        "recency_days", "total_orders", "total_spent", "avg_order_value"]].copy()
    result.to_csv(PROCESSED / "churn_predictions.csv", index=False)
    joblib.dump(model, MODELS / "churn_model.pkl")
    joblib.dump(FEATURE_COLS, MODELS / "churn_feature_cols.pkl")

    metrics = {
        "auc_roc": auc,
        "precision_top20": precision_top20,
        "f1": f1_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
    }

    logger.info("✅ Churn model saved → models/churn_model.pkl")
    return model, metrics, FEATURE_COLS, X_test, y_test, y_prob


def run_churn():
    logger.info("=== Churn Prediction Starting ===")
    features = build_churn_features()
    model, metrics, feature_cols, X_test, y_test, y_prob = train_churn_model(features)
    logger.info("=== Churn Prediction Complete ===")
    return model, metrics


if __name__ == "__main__":
    run_churn()
