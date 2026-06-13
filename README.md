# 📊 RetailPulse – AI-Powered Customer Analytics & Demand Forecasting Platform

> End-to-End Data Science & Analytics Solution for Retail Demand Prediction & Customer Insights  
> **Zidio Development** | March 2026 | Version 2.0

---

## 🚀 Quick Start (3 Steps)

### Step 1 – Create virtual environment & install dependencies
```bash
cd RetailPulse
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Step 2 – Run the full pipeline
```bash
python run_pipeline.py
```
This generates synthetic retail data and trains all models (~3–8 minutes depending on your machine).

### Step 3 – Launch the dashboard
```bash
streamlit run src/dashboard/app.py
```
Open your browser at **http://localhost:8501**

---

## 📁 Project Structure

```
RetailPulse/
├── data/
│   ├── raw/                    # Generated raw data (CSV)
│   └── processed/              # Model outputs & predictions
├── models/                     # Trained model files (.pkl)
├── logs/                       # Pipeline execution logs
├── src/
│   ├── ingestion/
│   │   └── data_generator.py   # Synthetic retail data generation
│   ├── segmentation/
│   │   └── rfm_segmentation.py # RFM + K-Means customer segmentation
│   ├── forecasting/
│   │   └── demand_forecast.py  # Prophet demand forecasting
│   ├── churn/
│   │   └── churn_prediction.py # XGBoost churn prediction + SHAP
│   ├── inventory/
│   │   └── inventory_optimizer.py # EOQ + reorder recommendations
│   └── dashboard/
│       └── app.py              # Streamlit multi-page dashboard
├── config/
│   └── settings.py             # Configuration constants
├── run_pipeline.py             # Full pipeline orchestrator
└── requirements.txt
```

---

## 🧠 Modules

| Module | Algorithm | Key Output | Performance Target |
|--------|-----------|------------|-------------------|
| Customer Segmentation | RFM + K-Means | 6–8 customer segments | Silhouette > 0.4 |
| Demand Forecasting | Prophet | 30-day sales forecast | MAPE ≤ 12% |
| Churn Prediction | XGBoost | Churn probability per customer | AUC-ROC ≥ 0.88 |
| Inventory Optimization | EOQ + Safety Stock | Reorder recommendations | Reduce stockouts 30–50% |

---

## 📊 Dashboard Pages

- **Overview** – KPIs, revenue trends, category & region breakdown
- **Demand Forecast** – 30-day forecast, confidence bands, what-if analysis
- **Customer Segments** – RFM scatter, segment stats, region breakdown
- **Churn Risk** – Risk distribution, top at-risk customers, recency analysis
- **Inventory** – Stock alerts, reorder table, days-of-stock by category
- **Deep Dive** – Time heatmaps, product ranking, customer lookup

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11 |
| ML/Data | Pandas, NumPy, Scikit-learn, XGBoost |
| Forecasting | Prophet + PyTorch LSTM |
| Explainability | SHAP |
| Dashboard | Streamlit + Plotly |
| Experiment Tracking | MLflow |
| Monitoring | Evidently AI |

---

## 📝 Notes

- The project uses **synthetic data** generated to mimic realistic Indian retail patterns (seasonal peaks, Diwali boost, weekend effects)
- All models are saved to `models/` and can be reloaded for inference
- Re-run `python run_pipeline.py` anytime to regenerate data and retrain models
- Prophet installation may require `pystan` — if it fails, the forecasting module automatically falls back to a trend model

---

*Crafted with precision and modern data science principles · Zidio Development · March 2026*
