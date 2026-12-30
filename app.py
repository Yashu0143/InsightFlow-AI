
import hashlib
from io import BytesIO
from contextlib import contextmanager

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import IsolationForest

from models.forecasting import (
    train_forecasting_model,
    forecast_next_7_days,
    save_model
)

from models.customer_segmentation import perform_customer_segmentation
from ai.copilot import get_business_insight


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="InsightFlow AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #080D1A;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #101827;
    border-right: 1px solid #243247;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

h1, h2, h3 {
    color: #F8FAFC;
}

p, label {
    color: #CBD5E1;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #17243A, #101827);
    border: 1px solid #263A55;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
}

.stButton button {
    background: linear-gradient(90deg, #2563EB, #06B6D4);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

.stDownloadButton button {
    background: #17243A;
    color: white;
    border: 1px solid #38BDF8;
    border-radius: 8px;
}

[data-testid="stStatusWidget"] {
    display: none;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# CENTRAL LOADING ANIMATION
# =========================================================

@contextmanager
def insightflow_loader():

    placeholder = st.empty()

    placeholder.markdown("""
    <style>

    .if-loader-container {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(8,13,26,0.96);
        z-index: 999999;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .if-orbit {
        width: 110px;
        height: 110px;
        position: relative;
        display: flex;
        justify-content: center;
        align-items: center;
    }

    .if-core {
        width: 30px;
        height: 30px;
        border-radius: 50%;
        background: #38BDF8;
        box-shadow: 0 0 20px #38BDF8, 0 0 50px #2563EB;
        animation: if-pulse 1.2s infinite ease-in-out;
    }

    .if-ring {
        position: absolute;
        width: 90px;
        height: 90px;
        border: 2px solid transparent;
        border-top-color: #38BDF8;
        border-right-color: #2563EB;
        border-radius: 50%;
        animation: if-spin 1s linear infinite;
    }

    .if-ring-two {
        position: absolute;
        width: 110px;
        height: 110px;
        border: 2px solid transparent;
        border-bottom-color: #06B6D4;
        border-left-color: #818CF8;
        border-radius: 50%;
        animation: if-spin 1.6s linear infinite reverse;
    }

    @keyframes if-spin {
        to { transform: rotate(360deg); }
    }

    @keyframes if-pulse {
        0%, 100% { transform: scale(0.8); opacity: 0.7; }
        50% { transform: scale(1.2); opacity: 1; }
    }

    </style>

    <div class="if-loader-container">
        <div class="if-orbit">
            <div class="if-ring"></div>
            <div class="if-ring-two"></div>
            <div class="if-core"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    try:
        yield
    finally:
        placeholder.empty()


# =========================================================
# DATA LOADING
# =========================================================

def load_uploaded_file(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    if uploaded_file.name.lower().endswith(".csv"):
        original_data = pd.read_csv(BytesIO(file_bytes))

    elif uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        original_data = pd.read_excel(BytesIO(file_bytes))

    else:
        raise ValueError("Upload a CSV or Excel file.")

    required_columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in original_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return original_data


def prepare_sales_data(original_data):

    data = original_data.copy()

    data["InvoiceDate"] = pd.to_datetime(
        data["InvoiceDate"],
        errors="coerce"
    )

    data["Quantity"] = pd.to_numeric(
        data["Quantity"],
        errors="coerce"
    )

    data["UnitPrice"] = pd.to_numeric(
        data["UnitPrice"],
        errors="coerce"
    )

    data["Revenue"] = data["Quantity"] * data["UnitPrice"]

    data = data.dropna(
        subset=["InvoiceDate", "Quantity", "UnitPrice"]
    )

    data = data[
        (data["Quantity"] > 0) &
        (data["UnitPrice"] > 0)
    ].copy()

    data = data[
        ~data["InvoiceNo"].astype(str).str.startswith("C")
    ].copy()

    return data


# =========================================================
# BUSINESS CONTEXT
# =========================================================

def build_business_context(data):

    total_revenue = data["Revenue"].sum()
    total_orders = data["InvoiceNo"].nunique()
    total_customers = data["CustomerID"].nunique()
    total_products = data["StockCode"].nunique()

    top_products = (
        data.groupby("Description")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
    )

    top_countries = (
        data.groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
    )

    monthly_revenue = (
        data.set_index("InvoiceDate")["Revenue"]
        .resample("ME")
        .sum()
        .tail(6)
    )

    return f"""
    Business Analytics Summary

    Total Revenue: £{total_revenue:,.2f}
    Total Orders: {total_orders}
    Total Customers: {total_customers}
    Total Products: {total_products}

    Top Products:
    {top_products.to_string()}

    Top Countries:
    {top_countries.to_string()}

    Last Six Months Revenue:
    {monthly_revenue.to_string()}

    Use only supplied figures.
    Do not invent metrics.
    Give simple and actionable recommendations.
    """


# =========================================================
# SESSION STATE
# =========================================================

if "copilot_messages" not in st.session_state:
    st.session_state["copilot_messages"] = []

if "current_file_hash" not in st.session_state:
    st.session_state["current_file_hash"] = None


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown(
    "# <span style='color:#38BDF8'>InsightFlow</span> AI",
    unsafe_allow_html=True
)

st.sidebar.caption("Intelligent Business Analytics Platform")

st.sidebar.divider()

# UNIQUE FILE UPLOADER KEY - DUPLICATE ID FIX
uploaded_file = st.sidebar.file_uploader(
    "Upload Retail Dataset",
    type=["csv", "xlsx", "xls"],
    key="insightflow_main_dataset_uploader"
)

pages = [
    "Overview",
    "Sales Analytics",
    "Data Explorer",
    "Forecast Lab",
    "Anomaly Monitor",
    "Customer Segmentation",
    "AI Copilot"
]

selected_page = st.sidebar.radio(
    "Navigation",
    pages,
    key="insightflow_navigation"
)

st.sidebar.divider()
st.sidebar.caption("Python | Machine Learning | Generative AI")


# =========================================================
# DATASET CHECK
# =========================================================

if uploaded_file is None:

    st.title("📊 InsightFlow AI")

    st.markdown("""
    ### Intelligent Business Analytics and Prediction Platform

    Upload your retail dataset to explore:

    - Business performance analytics
    - AI sales forecasting
    - Revenue anomaly detection
    - Customer segmentation
    - Generative AI business insights

    **Supported formats:** CSV, XLSX, XLS
    """)

    st.info("Upload your Online Retail dataset from the sidebar.")

    st.stop()


# =========================================================
# LOAD DATA
# =========================================================

try:

    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.md5(file_bytes).hexdigest()

    if st.session_state["current_file_hash"] != file_hash:

        with insightflow_loader():

            original_data = load_uploaded_file(uploaded_file)
            sales_data = prepare_sales_data(original_data)

        st.session_state["current_file_hash"] = file_hash
        st.session_state["copilot_messages"] = []

        st.session_state["original_data"] = original_data
        st.session_state["sales_data"] = sales_data

    else:

        original_data = st.session_state["original_data"]
        sales_data = st.session_state["sales_data"]

except Exception as e:

    st.error(f"Dataset loading failed: {e}")
    st.stop()


if sales_data.empty:
    st.error("No valid sales records found.")
    st.stop()


# =========================================================
# OVERVIEW
# =========================================================

if selected_page == "Overview":

    st.title("Business Overview")
    st.caption("Your retail business at a glance")

    total_revenue = sales_data["Revenue"].sum()
    total_orders = sales_data["InvoiceNo"].nunique()
    total_customers = sales_data["CustomerID"].nunique()
    total_products = sales_data["StockCode"].nunique()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Revenue", f"£{total_revenue:,.2f}")
    c2.metric("Total Orders", f"{total_orders:,}")
    c3.metric("Customers", f"{total_customers:,}")
    c4.metric("Products", f"{total_products:,}")

    st.divider()

    daily_revenue = (
        sales_data.groupby(sales_data["InvoiceDate"].dt.date)["Revenue"]
        .sum()
        .reset_index()
    )

    daily_revenue.columns = ["Date", "Revenue"]

    fig = px.line(
        daily_revenue,
        x="Date",
        y="Revenue",
        markers=True,
        title="Daily Revenue Trend"
    )

    fig.update_layout(template="plotly_dark")

    st.plotly_chart(fig, use_container_width=True)

    country_revenue = (
        sales_data.groupby("Country")["Revenue"]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    fig = px.bar(
        country_revenue,
        x="Country",
        y="Revenue",
        title="Top 10 Countries by Revenue"
    )

    fig.update_layout(template="plotly_dark")

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# SALES ANALYTICS
# =========================================================

elif selected_page == "Sales Analytics":

    st.title("Sales Analytics")
    st.caption("Understand revenue, products and market performance")

    monthly_data = (
        sales_data.set_index("InvoiceDate")["Revenue"]
        .resample("ME")
        .sum()
        .reset_index()
    )

    fig = px.bar(
        monthly_data,
        x="InvoiceDate",
        y="Revenue",
        title="Monthly Revenue"
    )

    fig.update_layout(template="plotly_dark")

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        top_products = (
            sales_data.groupby("Description")["Revenue"]
            .sum()
            .nlargest(10)
            .reset_index()
        )

        fig = px.bar(
            top_products,
            x="Revenue",
            y="Description",
            orientation="h",
            title="Top 10 Products"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        country_data = (
            sales_data.groupby("Country")["Revenue"]
            .sum()
            .nlargest(10)
            .reset_index()
        )

        fig = px.bar(
            country_data,
            x="Revenue",
            y="Country",
            orientation="h",
            title="Top 10 Countries"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)


# =========================================================
# DATA EXPLORER
# =========================================================

elif selected_page == "Data Explorer":

    st.title("Data Explorer")

    st.subheader("Dataset Preview")

    st.dataframe(
        original_data.head(100),
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", f"{len(original_data):,}")
    c2.metric("Columns", len(original_data.columns))
    c3.metric(
        "Duplicate Rows",
        f"{original_data.duplicated().sum():,}"
    )

    st.subheader("Missing Values")

    missing_data = (
        original_data.isnull()
        .sum()
        .reset_index()
    )

    missing_data.columns = ["Column", "Missing Values"]

    st.dataframe(missing_data, use_container_width=True)

    st.subheader("Column Data Types")

    dtype_data = pd.DataFrame({
        "Column": original_data.columns,
        "Data Type": original_data.dtypes.astype(str).values
    })

    st.dataframe(dtype_data, use_container_width=True)

    st.download_button(
        "Download Original Dataset",
        original_data.to_csv(index=False),
        "insightflow_original_data.csv",
        "text/csv"
    )


# =========================================================
# FORECAST LAB
# =========================================================

elif selected_page == "Forecast Lab":

    st.title("Forecast Lab")
    st.caption("XGBoost-powered sales prediction")

    try:

        training_series = (
            sales_data.groupby("InvoiceDate")["Revenue"]
            .sum()
            .sort_index()
        )

        training_series.index = pd.to_datetime(training_series.index)

        training_series = training_series.resample("D").sum()

        with insightflow_loader():

            # Correct four-value return structure
            model, metrics, feature_data, feature_columns = (
                train_forecasting_model(training_series)
            )

            forecast_result = forecast_next_7_days(
                model,
                training_series,
                feature_columns
            )

            save_model(model)

        st.subheader("Model Performance")

        c1, c2 = st.columns(2)

        c1.metric(
            "Mean Absolute Error",
            f"£{metrics['MAE']:,.2f}"
        )

        c2.metric(
            "Root Mean Squared Error",
            f"£{metrics['RMSE']:,.2f}"
        )

        st.divider()

        st.subheader("Next 7 Days Sales Forecast")

        st.dataframe(
            forecast_result,
            use_container_width=True
        )

        fig = px.line(
            forecast_result,
            x="Date",
            y="Predicted Revenue",
            markers=True,
            title="Predicted Daily Revenue"
        )

        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Date",
            yaxis_title="Predicted Revenue (£)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download 7-Day Forecast",
            forecast_result.to_csv(index=False),
            "insightflow_7_day_forecast.csv",
            "text/csv"
        )

        st.caption(
            "Forecasts extrapolate from the historical transactions "
            "in the uploaded dataset."
        )

    except Exception as e:

        st.error(f"Forecasting failed: {e}")


# =========================================================
# ANOMALY MONITOR
# =========================================================

elif selected_page == "Anomaly Monitor":

    st.title("Anomaly Monitor")
    st.caption("Detect unusual daily revenue patterns")

    daily_data = (
        sales_data.groupby(sales_data["InvoiceDate"].dt.date)["Revenue"]
        .sum()
        .reset_index()
    )

    daily_data.columns = ["Date", "Revenue"]

    if len(daily_data) < 10:

        st.warning("At least 10 days of sales data are required.")

    else:

        contamination = st.slider(
            "Expected anomaly proportion",
            min_value=0.01,
            max_value=0.20,
            value=0.05,
            step=0.01,
            key="anomaly_contamination"
        )

        model = IsolationForest(
            contamination=contamination,
            random_state=42
        )

        daily_data["Anomaly"] = model.fit_predict(
            daily_data[["Revenue"]]
        )

        daily_data["Status"] = daily_data["Anomaly"].map({
            1: "Normal",
            -1: "Anomaly"
        })

        normal_count = (daily_data["Anomaly"] == 1).sum()
        anomaly_count = (daily_data["Anomaly"] == -1).sum()

        c1, c2 = st.columns(2)

        c1.metric("Normal Days", int(normal_count))
        c2.metric("Anomalies Detected", int(anomaly_count))

        fig = px.scatter(
            daily_data,
            x="Date",
            y="Revenue",
            color="Status",
            title="Daily Revenue Anomaly Detection",
            color_discrete_map={
                "Normal": "#22C55E",
                "Anomaly": "#EF4444"
            }
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Detected Anomalies")

        anomalies = daily_data[
            daily_data["Anomaly"] == -1
        ]

        st.dataframe(anomalies, use_container_width=True)

        st.download_button(
            "Download Anomaly Report",
            daily_data.to_csv(index=False),
            "insightflow_anomaly_report.csv",
            "text/csv"
        )


# =========================================================
# CUSTOMER SEGMENTATION
# =========================================================

elif selected_page == "Customer Segmentation":

    st.title("Customer Segmentation")
    st.caption("RFM analysis and K-Means clustering")

    try:

        with insightflow_loader():

            segmentation_data = perform_customer_segmentation(
                sales_data.copy(),
                n_clusters=5
            )

        if segmentation_data.empty:

            st.warning("No customers available for segmentation.")

        else:

            st.subheader("Customer Segmentation Summary")

            total_customers = segmentation_data["CustomerID"].nunique()
            total_segments = segmentation_data["Segment"].nunique()

            c1, c2 = st.columns(2)

            c1.metric("Customers Segmented", f"{total_customers:,}")
            c2.metric("Customer Segments", total_segments)

            segment_counts = (
                segmentation_data["Segment"]
                .value_counts()
                .reset_index()
            )

            segment_counts.columns = ["Segment", "Customers"]

            col1, col2 = st.columns(2)

            with col1:

                fig = px.pie(
                    segment_counts,
                    names="Segment",
                    values="Customers",
                    title="Customer Distribution by Segment",
                    hole=0.45
                )

                fig.update_layout(template="plotly_dark")

                st.plotly_chart(fig, use_container_width=True)

            with col2:

                revenue_by_segment = (
                    segmentation_data.groupby("Segment")["Monetary"]
                    .sum()
                    .reset_index()
                )

                fig = px.bar(
                    revenue_by_segment,
                    x="Segment",
                    y="Monetary",
                    title="Revenue Contribution by Segment"
                )

                fig.update_layout(template="plotly_dark")

                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Customer Details")

            selected_segment = st.selectbox(
                "Filter Customer Segment",
                ["All"] + sorted(
                    segmentation_data["Segment"].dropna().unique().tolist()
                ),
                key="customer_segment_filter"
            )

            filtered_data = segmentation_data.copy()

            if selected_segment != "All":

                filtered_data = filtered_data[
                    filtered_data["Segment"] == selected_segment
                ]

            st.dataframe(filtered_data, use_container_width=True)

            st.download_button(
                "Download Customer Segmentation",
                filtered_data.to_csv(index=False),
                "insightflow_customer_segments.csv",
                "text/csv"
            )

    except Exception as e:

        st.error(f"Customer segmentation failed: {e}")


# =========================================================
# AI COPILOT
# =========================================================

elif selected_page == "AI Copilot":

    st.title("AI Business Copilot")
    st.caption("Ask questions about your business data")

    business_context = build_business_context(sales_data)

    st.markdown("""
    Ask questions such as:

    - What are the major business trends?
    - Which products generate the most revenue?
    - How can I improve business performance?
    - What are the key insights from this dataset?
    """)

    for message in st.session_state["copilot_messages"]:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input(
        "Ask your business question..."
    )

    if user_question:

        st.session_state["copilot_messages"].append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner("Analyzing your business data..."):

                try:

                    response = get_business_insight(
                        user_question,
                        business_context
                    )

                    st.markdown(response)

                    st.session_state["copilot_messages"].append({
                        "role": "assistant",
                        "content": response
                    })

                except Exception as e:

                    error_message = f"AI Copilot error: {e}"

                    st.error(error_message)

                    st.session_state["copilot_messages"].append({
                        "role": "assistant",
                        "content": error_message
                    })

    if st.button("Clear Conversation", key="clear_copilot"):

        st.session_state["copilot_messages"] = []
        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
<div style="text-align:center; color:#64748B; padding:15px;">
    InsightFlow AI | Intelligent Business Analytics and Prediction Platform
</div>
""", unsafe_allow_html=True)
