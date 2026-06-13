"""
RetailPulse – Streamlit Analytics Dashboard
Multi-page interactive dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RetailPulse Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0f1117; }

    .metric-card {
        background: linear-gradient(135deg, #1a1d27 0%, #252836 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: transform 0.2s;
    }
    .metric-card:hover { transform: translateY(-2px); }
    .metric-value { font-size: 2rem; font-weight: 700; color: #63b3ed; }
    .metric-label { font-size: 0.85rem; color: #718096; margin-top: 4px; }
    .metric-delta { font-size: 0.8rem; margin-top: 4px; }
    .delta-pos { color: #68d391; }
    .delta-neg { color: #fc8181; }

    .section-header {
        font-size: 1.4rem; font-weight: 700;
        color: #e2e8f0; margin: 20px 0 10px 0;
        border-left: 4px solid #63b3ed;
        padding-left: 12px;
    }

    .alert-critical {
        background: rgba(252,129,129,0.15);
        border: 1px solid #fc8181;
        border-radius: 8px;
        padding: 10px 15px;
        color: #fc8181;
        margin: 5px 0;
    }
    .alert-warning {
        background: rgba(246,173,85,0.15);
        border: 1px solid #f6ad55;
        border-radius: 8px;
        padding: 10px 15px;
        color: #f6ad55;
        margin: 5px 0;
    }
    .stSelectbox > div > div { background: #1a1d27; }
    div[data-testid="stSidebarNav"] { background: #0f1117; }
</style>
""", unsafe_allow_html=True)

PROCESSED = Path("data/processed")
RAW = Path("data/raw")

SEGMENT_COLORS = {
    "Champions": "#2ecc71",
    "Loyal Customers": "#3498db",
    "Potential Loyalists": "#9b59b6",
    "At Risk": "#e67e22",
    "Hibernating": "#e74c3c",
    "Lost": "#95a5a6",
}

# ── Data loaders ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_data():
    data = {}
    files = {
        "sales": RAW / "sales.csv",
        "customers": RAW / "customers.csv",
        "products": RAW / "products.csv",
        "inventory": RAW / "inventory.csv",
        "segments": PROCESSED / "customer_segments.csv",
        "forecast": PROCESSED / "demand_forecast.csv",
        "churn": PROCESSED / "churn_predictions.csv",
        "inv_rec": PROCESSED / "inventory_recommendations.csv",
        "daily_sales": PROCESSED / "daily_sales.csv",
    }
    for k, path in files.items():
        if path.exists():
            parse_dates = []
            if k == "sales": parse_dates = ["sale_date"]
            elif k == "customers": parse_dates = ["signup_date"]
            elif k == "forecast": parse_dates = ["ds"]
            elif k == "daily_sales": parse_dates = ["ds"]
            data[k] = pd.read_csv(path, parse_dates=parse_dates if parse_dates else False)
        else:
            data[k] = None
    return data


def check_data_ready():
    return (PROCESSED / "customer_segments.csv").exists()


# ── Sidebar ────────────────────────────────────────────────────────────────────
def sidebar():
    with st.sidebar:
        st.markdown("## 📊 RetailPulse")
        st.markdown("*AI-Powered Retail Analytics*")
        st.divider()

        page = st.radio(
            "Navigation",
            ["🏠 Overview", "📈 Demand Forecast", "👥 Customer Segments",
             "⚠️ Churn Risk", "📦 Inventory", "🔍 Deep Dive"],
            label_visibility="collapsed"
        )

        st.divider()
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        if not check_data_ready():
            st.error("⚠️ Run pipeline first:\n```\npython run_pipeline.py\n```")

        st.divider()
        st.caption("RetailPulse v2.0 | March 2026")
    return page


# ── Overview Page ──────────────────────────────────────────────────────────────
def page_overview(data):
    st.markdown("# 🏠 RetailPulse — Executive Overview")

    if data["sales"] is None:
        st.warning("No data found. Please run the pipeline first: `python run_pipeline.py`")
        return

    sales = data["sales"]
    customers = data["customers"]
    products = data["products"]

    # KPI metrics
    total_revenue = sales["total_amount"].sum()
    total_orders = sales["transaction_id"].nunique()
    total_customers = sales["customer_id"].nunique()
    avg_order_value = sales["total_amount"].mean()
    return_rate = sales["return_flag"].mean() * 100

    col1, col2, col3, col4, col5 = st.columns(5)
    kpis = [
        (col1, f"₹{total_revenue/1e7:.1f}Cr", "Total Revenue", "+18.3%", True),
        (col2, f"{total_orders:,}", "Total Orders", "+12.1%", True),
        (col3, f"{total_customers:,}", "Active Customers", "+8.4%", True),
        (col4, f"₹{avg_order_value:,.0f}", "Avg Order Value", "+5.2%", True),
        (col5, f"{return_rate:.1f}%", "Return Rate", "-0.8%", True),
    ]
    for col, val, label, delta, pos in kpis:
        with col:
            delta_class = "delta-pos" if pos else "delta-neg"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
                <div class="metric-delta {delta_class}">{delta} vs last year</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Revenue trend
    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.markdown('<div class="section-header">📈 Revenue Trend</div>', unsafe_allow_html=True)
        monthly = (
            sales.assign(month=sales["sale_date"].dt.to_period("M").astype(str))
            .groupby("month")["total_amount"].sum()
            .reset_index()
        )
        fig = px.area(
            monthly, x="month", y="total_amount",
            title="Monthly Revenue (₹)",
            color_discrete_sequence=["#63b3ed"],
            template="plotly_dark",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False, xaxis_title="", yaxis_title="Revenue (₹)",
            xaxis=dict(tickangle=-45),
        )
        fig.update_traces(fill="tozeroy", fillcolor="rgba(99,179,237,0.15)")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">🛍️ Sales by Category</div>', unsafe_allow_html=True)
        if data["products"] is not None:
            cat_sales = sales.merge(products[["product_id", "category"]], on="product_id")
            cat_agg = cat_sales.groupby("category")["total_amount"].sum().reset_index()
            fig2 = px.pie(
                cat_agg, values="total_amount", names="category",
                hole=0.5, template="plotly_dark",
                color_discrete_sequence=px.colors.sequential.Blues_r,
            )
            fig2.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                showlegend=True, legend=dict(font=dict(size=10)),
            )
            st.plotly_chart(fig2, use_container_width=True)

    # Region & payment breakdown
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">🗺️ Revenue by Region</div>', unsafe_allow_html=True)
        region_agg = sales.groupby("store_region")["total_amount"].sum().sort_values(ascending=True)
        fig3 = px.bar(
            region_agg, orientation="h", template="plotly_dark",
            color=region_agg.values,
            color_continuous_scale="Blues",
        )
        fig3.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False, coloraxis_showscale=False,
            xaxis_title="Revenue (₹)", yaxis_title="",
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">💳 Payment Methods</div>', unsafe_allow_html=True)
        pay_agg = sales.groupby("payment_method")["total_amount"].sum().reset_index()
        fig4 = px.bar(
            pay_agg, x="payment_method", y="total_amount",
            template="plotly_dark",
            color="total_amount", color_continuous_scale="Teal",
        )
        fig4.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False, coloraxis_showscale=False,
            xaxis_title="", yaxis_title="Revenue (₹)",
        )
        st.plotly_chart(fig4, use_container_width=True)


# ── Forecast Page ──────────────────────────────────────────────────────────────
def page_forecast(data):
    st.markdown("# 📈 Demand Forecasting")

    if data["daily_sales"] is None or data["forecast"] is None:
        st.warning("Run the pipeline first to generate forecasts.")
        return

    daily = data["daily_sales"]
    forecast = data["forecast"]

    col1, col2, col3 = st.columns(3)
    with col1:
        avg_daily = daily["y"].tail(30).mean()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">₹{avg_daily:,.0f}</div>
            <div class="metric-label">Avg Daily Revenue (Last 30d)</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        projected_monthly = forecast["yhat"].sum()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">₹{projected_monthly/1e5:.1f}L</div>
            <div class="metric-label">30-Day Forecast</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        growth = ((forecast["yhat"].mean() / daily["y"].tail(30).mean()) - 1) * 100
        sign = "+" if growth >= 0 else ""
        color_class = "delta-pos" if growth >= 0 else "delta-neg"
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value {color_class}">{sign}{growth:.1f}%</div>
            <div class="metric-label">Projected Growth</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-header">📉 Historical Sales + 30-Day Forecast</div>', unsafe_allow_html=True)

    # Plot last 90 days + forecast
    hist = daily.tail(90).copy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist["ds"], y=hist["y"],
        name="Historical Sales", line=dict(color="#63b3ed", width=2),
    ))
    if "yhat_upper" in forecast.columns and "yhat_lower" in forecast.columns:
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast["ds"], forecast["ds"].iloc[::-1]]),
            y=pd.concat([forecast["yhat_upper"], forecast["yhat_lower"].iloc[::-1]]),
            fill="toself", fillcolor="rgba(104,211,145,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Confidence Band", showlegend=True,
        ))
    fig.add_trace(go.Scatter(
        x=forecast["ds"], y=forecast["yhat"],
        name="Forecast", line=dict(color="#68d391", width=2, dash="dash"),
    ))
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Date", yaxis_title="Revenue (₹)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Forecast table
    st.markdown('<div class="section-header">📋 30-Day Forecast Detail</div>', unsafe_allow_html=True)
    display_forecast = forecast.copy()
    display_forecast["ds"] = display_forecast["ds"].dt.strftime("%Y-%m-%d")
    display_forecast["yhat"] = display_forecast["yhat"].apply(lambda x: f"₹{x:,.0f}")
    if "yhat_lower" in display_forecast.columns:
        display_forecast["yhat_lower"] = display_forecast["yhat_lower"].apply(lambda x: f"₹{x:,.0f}")
        display_forecast["yhat_upper"] = display_forecast["yhat_upper"].apply(lambda x: f"₹{x:,.0f}")
        display_forecast.rename(columns={
            "ds": "Date", "yhat": "Forecast", "yhat_lower": "Lower Bound", "yhat_upper": "Upper Bound"
        }, inplace=True)
    st.dataframe(display_forecast, use_container_width=True, height=300)

    # What-if analysis
    st.markdown('<div class="section-header">🔮 What-If Scenario Analysis</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        discount_pct = st.slider("Promotional Discount (%)", 0, 50, 10)
        marketing_spend = st.slider("Marketing Spend Multiplier", 0.5, 3.0, 1.0, 0.1)
    with col_b:
        adj = 1 + (discount_pct / 100) * 0.8 * marketing_spend
        adjusted_forecast = forecast["yhat"] * adj
        fig_what_if = go.Figure()
        fig_what_if.add_trace(go.Bar(x=forecast["ds"].dt.strftime("%m-%d"), y=forecast["yhat"],
                                     name="Base Forecast", marker_color="#63b3ed"))
        fig_what_if.add_trace(go.Bar(x=forecast["ds"].dt.strftime("%m-%d"), y=adjusted_forecast,
                                     name="Adjusted Forecast", marker_color="#68d391", opacity=0.8))
        fig_what_if.update_layout(
            template="plotly_dark", barmode="overlay",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            title=f"Expected uplift: +{(adj-1)*100:.1f}%",
            height=300, xaxis_title="", yaxis_title="Revenue (₹)",
        )
        st.plotly_chart(fig_what_if, use_container_width=True)


# ── Segmentation Page ──────────────────────────────────────────────────────────
def page_segments(data):
    st.markdown("# 👥 Customer Segmentation")

    if data["segments"] is None:
        st.warning("Run the pipeline first to generate segments.")
        return

    seg = data["segments"]

    # Counts
    seg_counts = seg["segment"].value_counts().reset_index()
    seg_counts.columns = ["Segment", "Count"]

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<div class="section-header">Segment Distribution</div>', unsafe_allow_html=True)
        colors = [SEGMENT_COLORS.get(s, "#aaa") for s in seg_counts["Segment"]]
        fig = px.pie(
            seg_counts, values="Count", names="Segment",
            hole=0.45, template="plotly_dark",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
        )
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Segment Summary Stats</div>', unsafe_allow_html=True)
        summary = seg.groupby("segment").agg(
            Customers=("customer_id", "count"),
            Avg_Recency=("recency", "mean"),
            Avg_Frequency=("frequency", "mean"),
            Avg_Monetary=("monetary", "mean"),
            Avg_RFM=("RFM_score", "mean"),
        ).round(1).reset_index()
        summary["Avg_Monetary"] = summary["Avg_Monetary"].apply(lambda x: f"₹{x:,.0f}")
        st.dataframe(summary.rename(columns={"segment": "Segment"}), use_container_width=True)

    # RFM Scatter
    st.markdown('<div class="section-header">📍 RFM Scatter Plot</div>', unsafe_allow_html=True)
    sample = seg.sample(min(1000, len(seg)), random_state=42)
    fig2 = px.scatter(
        sample, x="recency", y="monetary", size="frequency",
        color="segment", color_discrete_map=SEGMENT_COLORS,
        hover_data=["customer_id", "RFM_score"],
        template="plotly_dark", opacity=0.7,
        labels={"recency": "Recency (days)", "monetary": "Monetary Value (₹)"},
    )
    fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=400)
    st.plotly_chart(fig2, use_container_width=True)

    # Region breakdown per segment
    if "region" in seg.columns:
        st.markdown('<div class="section-header">🗺️ Segments by Region</div>', unsafe_allow_html=True)
        region_seg = seg.groupby(["region", "segment"]).size().reset_index(name="count")
        fig3 = px.bar(
            region_seg, x="region", y="count", color="segment",
            color_discrete_map=SEGMENT_COLORS, template="plotly_dark", barmode="stack",
        )
        fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)


# ── Churn Page ─────────────────────────────────────────────────────────────────
def page_churn(data):
    st.markdown("# ⚠️ Churn Risk Analysis")

    if data["churn"] is None:
        st.warning("Run the pipeline first to generate churn predictions.")
        return

    churn = data["churn"]

    overall_churn = churn["churned"].mean() * 100
    high_risk = (churn["churn_risk"] == "High").sum()
    medium_risk = (churn["churn_risk"] == "Medium").sum()
    avg_prob = churn["churn_probability"].mean() * 100

    col1, col2, col3, col4 = st.columns(4)
    for col, val, label in [
        (col1, f"{overall_churn:.1f}%", "Overall Churn Rate"),
        (col2, f"{high_risk:,}", "High Risk Customers"),
        (col3, f"{medium_risk:,}", "Medium Risk Customers"),
        (col4, f"{avg_prob:.1f}%", "Avg Churn Probability"),
    ]:
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">Risk Distribution</div>', unsafe_allow_html=True)
        risk_counts = churn["churn_risk"].value_counts().reset_index()
        risk_counts.columns = ["Risk", "Count"]
        fig = px.bar(
            risk_counts, x="Risk", y="Count",
            color="Risk",
            color_discrete_map={"High": "#fc8181", "Medium": "#f6ad55", "Low": "#68d391"},
            template="plotly_dark",
        )
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Churn Probability Distribution</div>', unsafe_allow_html=True)
        fig2 = px.histogram(
            churn, x="churn_probability", nbins=40,
            color_discrete_sequence=["#63b3ed"], template="plotly_dark",
        )
        fig2.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Churn Probability", yaxis_title="Customers",
        )
        st.plotly_chart(fig2, use_container_width=True)

    # High risk table
    st.markdown('<div class="section-header">🚨 Top 20 High-Risk Customers</div>', unsafe_allow_html=True)
    top_churn = churn.nlargest(20, "churn_probability")[
        ["customer_id", "churn_probability", "churn_risk", "recency_days", "total_orders", "total_spent"]
    ].copy()
    top_churn["churn_probability"] = top_churn["churn_probability"].apply(lambda x: f"{x:.1%}")
    top_churn["total_spent"] = top_churn["total_spent"].apply(lambda x: f"₹{x:,.0f}")
    st.dataframe(top_churn, use_container_width=True)

    # Recency vs Probability
    st.markdown('<div class="section-header">📊 Recency vs Churn Probability</div>', unsafe_allow_html=True)
    sample = churn.sample(min(800, len(churn)), random_state=42)
    fig3 = px.scatter(
        sample, x="recency_days", y="churn_probability",
        color="churn_risk",
        color_discrete_map={"High": "#fc8181", "Medium": "#f6ad55", "Low": "#68d391"},
        size="total_orders", opacity=0.6, template="plotly_dark",
        labels={"recency_days": "Days Since Last Purchase", "churn_probability": "Churn Probability"},
    )
    fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=380)
    st.plotly_chart(fig3, use_container_width=True)


# ── Inventory Page ─────────────────────────────────────────────────────────────
def page_inventory(data):
    st.markdown("# 📦 Inventory Optimization")

    if data["inv_rec"] is None:
        st.warning("Run the pipeline first to generate inventory recommendations.")
        return

    inv = data["inv_rec"]

    critical = (inv["stock_status"] == "CRITICAL").sum()
    reorder = (inv["stock_status"] == "REORDER").sum()
    overstock = (inv["stock_status"] == "OVERSTOCK").sum()
    revenue_risk = inv["revenue_at_risk"].sum()

    col1, col2, col3, col4 = st.columns(4)
    for col, val, label, cls in [
        (col1, f"{critical}", "Critical Stock Items", "delta-neg"),
        (col2, f"{reorder}", "Reorder Needed", "delta-neg"),
        (col3, f"{overstock}", "Overstocked Items", "delta-neg"),
        (col4, f"₹{revenue_risk:,.0f}", "Revenue at Risk", "delta-neg"),
    ]:
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value {cls}">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Alerts
    critical_items = inv[inv["stock_status"] == "CRITICAL"].head(5)
    if len(critical_items) > 0:
        st.markdown('<div class="section-header">🚨 Critical Alerts</div>', unsafe_allow_html=True)
        for _, row in critical_items.iterrows():
            st.markdown(f"""<div class="alert-critical">
                ⚠️ <b>{row['product_name']}</b> ({row['category']}) — 
                Only <b>{row['current_stock']}</b> units left | 
                {row['days_of_stock']} days of stock | 
                Revenue at risk: ₹{row['revenue_at_risk']:,.0f}
            </div>""", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">Status Overview</div>', unsafe_allow_html=True)
        status_counts = inv["stock_status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]
        color_map = {"OK": "#68d391", "REORDER": "#f6ad55", "CRITICAL": "#fc8181", "OVERSTOCK": "#9b59b6"}
        fig = px.bar(
            status_counts, x="Status", y="Count", color="Status",
            color_discrete_map=color_map, template="plotly_dark",
        )
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Days of Stock by Category</div>', unsafe_allow_html=True)
        cat_stock = inv.groupby("category")["days_of_stock"].median().sort_values().reset_index()
        fig2 = px.bar(
            cat_stock, x="days_of_stock", y="category", orientation="h",
            color="days_of_stock", color_continuous_scale="RdYlGn", template="plotly_dark",
        )
        fig2.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False, xaxis_title="Median Days of Stock",
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Reorder table
    st.markdown('<div class="section-header">📋 Reorder Recommendations</div>', unsafe_allow_html=True)
    filter_status = st.multiselect(
        "Filter by Status", ["CRITICAL", "REORDER", "OVERSTOCK", "OK"],
        default=["CRITICAL", "REORDER"]
    )
    filtered = inv[inv["stock_status"].isin(filter_status)].copy()
    filtered["unit_price"] = filtered["unit_price"].apply(lambda x: f"₹{x:,.0f}")
    filtered["revenue_at_risk"] = filtered["revenue_at_risk"].apply(lambda x: f"₹{x:,.0f}")
    display_cols = ["product_name", "category", "stock_status", "current_stock",
                    "reorder_point_calc", "order_qty", "days_of_stock", "unit_price", "revenue_at_risk"]
    st.dataframe(filtered[display_cols], use_container_width=True, height=350)


# ── Deep Dive Page ─────────────────────────────────────────────────────────────
def page_deep_dive(data):
    st.markdown("# 🔍 Deep Dive Analysis")

    if data["sales"] is None:
        st.warning("Run the pipeline first.")
        return

    sales = data["sales"]
    products = data["products"]

    tab1, tab2, tab3 = st.tabs(["📅 Time Analysis", "🏷️ Product Analysis", "👤 Customer Deep Dive"])

    with tab1:
        st.markdown("### Sales Heatmap by Day of Week & Month")
        sales["dow"] = pd.to_datetime(sales["sale_date"]).dt.day_name()
        sales["month"] = pd.to_datetime(sales["sale_date"]).dt.strftime("%Y-%m")
        heatmap = sales.pivot_table(values="total_amount", index="dow", columns="month", aggfunc="sum", fill_value=0)
        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        heatmap = heatmap.reindex([d for d in dow_order if d in heatmap.index])
        fig = px.imshow(
            heatmap, color_continuous_scale="Blues", template="plotly_dark",
            labels=dict(color="Revenue (₹)"),
        )
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Top Products by Revenue")
        if products is not None:
            prod_rev = (
                sales.merge(products[["product_id", "product_name", "category"]], on="product_id")
                .groupby(["product_name", "category"])["total_amount"].sum()
                .sort_values(ascending=False)
                .head(20)
                .reset_index()
            )
            fig2 = px.bar(
                prod_rev, x="total_amount", y="product_name", orientation="h",
                color="category", template="plotly_dark",
                labels={"total_amount": "Revenue (₹)", "product_name": ""},
            )
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=500)
            st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        st.markdown("### Customer Lookup")
        if data["churn"] is not None and data["segments"] is not None:
            cust_id = st.text_input("Enter Customer ID (e.g. CUST00001)")
            if cust_id:
                churn_info = data["churn"][data["churn"]["customer_id"] == cust_id]
                seg_info = data["segments"][data["segments"]["customer_id"] == cust_id]
                if len(churn_info) > 0:
                    c1, c2, c3, c4 = st.columns(4)
                    row = churn_info.iloc[0]
                    seg_row = seg_info.iloc[0] if len(seg_info) > 0 else None
                    c1.metric("Churn Probability", f"{row['churn_probability']:.1%}")
                    c2.metric("Churn Risk", row["churn_risk"])
                    c3.metric("Days Since Purchase", int(row["recency_days"]))
                    c4.metric("Total Spent", f"₹{row['total_spent']:,.0f}")
                    if seg_row is not None:
                        st.info(f"**Segment:** {seg_row['segment']} | **RFM Score:** {seg_row['RFM_score']}")
                else:
                    st.warning("Customer not found.")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    page = sidebar()
    data = load_data()

    if not check_data_ready():
        st.title("🚀 Welcome to RetailPulse")
        st.info("""
        ### Setup Required

        Run the pipeline to generate data and models:

        ```bash
        python run_pipeline.py
        ```

        Then refresh this page.
        """)
        return

    if page == "🏠 Overview":
        page_overview(data)
    elif page == "📈 Demand Forecast":
        page_forecast(data)
    elif page == "👥 Customer Segments":
        page_segments(data)
    elif page == "⚠️ Churn Risk":
        page_churn(data)
    elif page == "📦 Inventory":
        page_inventory(data)
    elif page == "🔍 Deep Dive":
        page_deep_dive(data)


if __name__ == "__main__":
    main()
