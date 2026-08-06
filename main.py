import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from datetime import datetime
from sklearn.preprocessing import StandardScaler


# PAGE CONFIG

st.set_page_config(
    page_title="RetailPulse Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# TITLE

st.title("📊 RetailPulse")
st.caption("AI Powered Retail Analytics Dashboard")

st.markdown("---")

# LOAD DATA & MODELS

@st.cache_data
def load_data():
    try:
        df = pd.read_excel("Online Retail.xlsx")
        return df
    except Exception as e:
        st.error(f"❌ Error loading dataset: {e}")
        return None


@st.cache_resource
def load_models():
    models = {}

    try:
        models["rfm"] = joblib.load("rfm_model.pkl")
    except:
        models["rfm"] = None

    try:
        models["forecast"] = joblib.load("forecast_model.pkl")
    except:
        models["forecast"] = None

    try:
        models["churn"] = joblib.load("churn_model.pkl")
    except:
        models["churn"] = None

    return models


# Load dataset
df = load_data()

models = load_models()

rfm_model = models["rfm"]
forecast_model = models["forecast"]
churn_model = models["churn"]



if df is None:
    st.stop()



df = df.drop_duplicates()

if "CustomerID" in df.columns:
    df = df.dropna(subset=["CustomerID"])
    df["CustomerID"] = df["CustomerID"].astype(int)

if "InvoiceDate" in df.columns:
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Create Total Amount column if it doesn't exist
if "TotalAmount" not in df.columns:
    if "Quantity" in df.columns and "UnitPrice" in df.columns:
        df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

if "InvoiceNo" in df.columns:
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

if "Quantity" in df.columns:
    df = df[df["Quantity"] > 0]

if "UnitPrice" in df.columns:
    df = df[df["UnitPrice"] > 0]

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main Background */
.main {
    background-color: #F8FAFC;
}

/* KPI Cards */
.metric-card{
    background: white;
    padding:18px;
    border-radius:15px;
    box-shadow:0px 4px 12px rgba(0,0,0,0.10);
    text-align:center;
    margin-bottom:15px;
}

.metric-title{
    font-size:16px;
    color:#666666;
}

.metric-value{
    font-size:28px;
    font-weight:bold;
    color:#1F77B4;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background-color:#0E1117;
}

section[data-testid="stSidebar"] *{
    color:white;
}

/* Header */
h1{
    color:#1F77B4;
    font-weight:700;
}

h2,h3{
    color:#2C3E50;
}

footer{
    visibility:hidden;
}

header{
    visibility:hidden;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.image(
    "https://img.icons8.com/color/96/combo-chart--v1.png",
    width=80
)

st.sidebar.title("RetailPulse")

st.sidebar.markdown("Navigation")

page = st.sidebar.radio(
    "go to",
    [
        "🏠 Home",
        "📊 Sales Dashboard",
        "👥 Customer Dashboard",
        "📈 Forecast Dashboard",
        "📦 Inventory Dashboard"
    ]
)

st.sidebar.markdown("---")

st.sidebar.subheader("Project Information")

st.sidebar.info("""
**RetailPulse**

AI Powered Retail Analytics Dashboard

Modules Included

• Sales Analytics

• Customer Segmentation

• Demand Forecasting

• Inventory Optimization

Built using:

✔ Streamlit

✔ Plotly

✔ Scikit-Learn

✔ Pandas
""")

st.sidebar.markdown("---")

st.sidebar.caption("Version 1.0")

# ==========================================
# HOME PAGE
# ==========================================

if page == "🏠 Home":

    st.title("📊 RetailPulse Dashboard")
    st.subheader("AI-Powered Retail Analytics & Business Intelligence")

    st.markdown("""
    Welcome to **RetailPulse**, an end-to-end retail analytics solution designed
    to help businesses understand sales performance, customer behavior,
    demand forecasting, churn prediction, and inventory optimization.
    """)

    st.markdown("---")

    # ================= KPI CARDS =================

    total_sales = df["TotalAmount"].sum()
    total_orders = df["InvoiceNo"].nunique()
    total_customers = df["CustomerID"].nunique()
    total_products = df["StockCode"].nunique()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="💰 Total Revenue",
            value=f"${total_sales:,.2f}"
        )

    with col2:
        st.metric(
            label="🛒 Orders",
            value=f"{total_orders:,}"
        )

    with col3:
        st.metric(
            label="👥 Customers",
            value=f"{total_customers:,}"
        )

    with col4:
        st.metric(
            label="📦 Products",
            value=f"{total_products:,}"
        )

    st.markdown("---")

    # ================= DATASET OVERVIEW =================

    left, right = st.columns([2,1])

    with left:

        st.subheader("📁 Dataset Overview")

        st.write(f"**Rows :** {df.shape[0]:,}")
        st.write(f"**Columns :** {df.shape[1]}")
        st.write(f"**Date Range :** {df['InvoiceDate'].min().date()}  ➜  {df['InvoiceDate'].max().date()}")

        st.dataframe(df.head(), use_container_width=True)

    with right:

        st.subheader("📌 Technologies")

        st.success("✔ Python")
        st.success("✔ Streamlit")
        st.success("✔ Pandas")
        st.success("✔ Plotly")
        st.success("✔ Scikit-Learn")
        st.success("✔ Machine Learning")

    st.markdown("---")

    # ================= PROJECT WORKFLOW =================

    st.subheader("🚀 Project Workflow")

    workflow = [
        "1️⃣ Data Collection",
        "2️⃣ Data Cleaning",
        "3️⃣ Feature Engineering",
        "4️⃣ Exploratory Data Analysis (EDA)",
        "5️⃣ Customer Segmentation (RFM)",
        "6️⃣ Demand Forecasting",
        "7️⃣ Churn Prediction",
        "8️⃣ Inventory Optimization",
        "9️⃣ Interactive Streamlit Dashboard"
    ]

    c1, c2, c3 = st.columns(3)

    with c1:
        for item in workflow[:3]:
            st.info(item)

    with c2:
        for item in workflow[3:6]:
            st.info(item)

    with c3:
        for item in workflow[6:]:
            st.info(item)

    st.markdown("---")

    # ================= MODEL STATUS =================

    st.subheader("🤖 Machine Learning Models")

    m1, m2, m3 = st.columns(3)

    with m1:
        if rfm_model is not None:
            st.success("✅ RFM Model Loaded")
        else:
            st.error("❌ RFM Model Missing")

    with m2:
        if forecast_model is not None:
            st.success("✅ Forecast Model Loaded")
        else:
            st.error("❌ Forecast Model Missing")

    with m3:
        if churn_model is not None:
            st.success("✅ Churn Model Loaded")
        else:
            st.error("❌ Churn Model Missing")

    st.markdown("---")

    st.subheader("📈 Business Objectives")

    st.markdown("""
- Increase revenue through data-driven decisions.
- Identify valuable customer segments.
- Forecast future product demand.
- Predict customer churn.
- Optimize inventory levels.
- Provide interactive business insights.
    """)

    st.markdown("---")

    st.caption("© 2026 RetailPulse | Developed using Streamlit & Machine Learning")

# ==========================================
# SALES DASHBOARD
# ==========================================

elif page == "📊 Sales Dashboard":

    st.title("📊 Sales Dashboard")
    st.markdown("Analyze sales performance across products, countries, and time.")

    # ======================
    # FILTERS
    # ======================

    col1, col2 = st.columns(2)

    with col1:
        countries = ["All"] + sorted(df["Country"].dropna().unique().tolist())
        selected_country = st.selectbox(
            "🌍 Select Country",
            countries
        )

    with col2:
        years = sorted(df["InvoiceDate"].dt.year.unique())
        selected_year = st.selectbox(
            "📅 Select Year",
            years
        )

    sales_df = df.copy()

    if selected_country != "All":
        sales_df = sales_df[sales_df["Country"] == selected_country]

    sales_df = sales_df[
        sales_df["InvoiceDate"].dt.year == selected_year
    ]

    # ======================
    # KPI CARDS
    # ======================

    revenue = sales_df["TotalAmount"].sum()
    orders = sales_df["InvoiceNo"].nunique()
    customers = sales_df["CustomerID"].nunique()
    avg_order = revenue / orders if orders else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("💰 Revenue", f"${revenue:,.2f}")
    c2.metric("🛒 Orders", f"{orders:,}")
    c3.metric("👥 Customers", f"{customers:,}")
    c4.metric("💵 Avg Order", f"${avg_order:,.2f}")

    st.markdown("---")

    # ======================
    # MONTHLY SALES
    # ======================

    monthly_sales = (
        sales_df
        .groupby(sales_df["InvoiceDate"].dt.to_period("M"))["TotalAmount"]
        .sum()
        .reset_index()
    )

    monthly_sales["InvoiceDate"] = monthly_sales["InvoiceDate"].astype(str)

    fig = px.line(
        monthly_sales,
        x="InvoiceDate",
        y="TotalAmount",
        markers=True,
        title="Monthly Revenue Trend"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ======================
    # TOP PRODUCTS
    # ======================

    col1, col2 = st.columns(2)

    with col1:

        top_products = (
            sales_df.groupby("Description")["TotalAmount"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            top_products,
            x="TotalAmount",
            y="Description",
            orientation="h",
            title="Top 10 Products"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        country_sales = (
            sales_df.groupby("Country")["TotalAmount"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            country_sales,
            x="Country",
            y="TotalAmount",
            title="Top Countries by Revenue"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ======================
    # SALES BY WEEKDAY
    # ======================

    sales_df["Weekday"] = sales_df["InvoiceDate"].dt.day_name()

    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    weekday_sales = (
        sales_df.groupby("Weekday")["TotalAmount"]
        .sum()
        .reindex(weekday_order)
        .reset_index()
    )

    fig = px.bar(
        weekday_sales,
        x="Weekday",
        y="TotalAmount",
        title="Sales by Weekday"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ======================
    # TOP CUSTOMERS
    # ======================

    top_customers = (
        sales_df.groupby("CustomerID")["TotalAmount"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig = px.pie(
        top_customers,
        names="CustomerID",
        values="TotalAmount",
        title="Top 10 Customers Contribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ======================
    # SALES TABLE
    # ======================

    st.subheader("📋 Sales Summary")

    summary = (
        sales_df.groupby("Country")
        .agg(
            Revenue=("TotalAmount", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique")
        )
        .reset_index()
    )

    st.dataframe(summary, use_container_width=True)

    csv = summary.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Sales Summary",
        csv,
        "sales_summary.csv",
        "text/csv"
    )

# ==========================================
# CUSTOMER DASHBOARD
# ==========================================

elif page == "👥 Customer Dashboard":

    st.title("👥 Customer Dashboard")
    st.markdown("Analyze customer behaviour, RFM metrics, and churn risk.")

    # -------------------------
    # CREATE RFM TABLE
    # -------------------------

    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerID")
        .agg({
            "InvoiceDate": lambda x: (reference_date - x.max()).days,
            "InvoiceNo": "nunique",
            "TotalAmount": "sum"
        })
        .reset_index()
    )

    rfm.columns = [
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary"
    ]

    # -------------------------
    # CUSTOMER SELECTION
    # -------------------------

    customer = st.selectbox(
        "Select Customer",
        sorted(rfm["CustomerID"].unique())
    )

    customer_data = rfm[rfm["CustomerID"] == customer]

    recency = int(customer_data["Recency"].iloc[0])
    frequency = int(customer_data["Frequency"].iloc[0])
    monetary = float(customer_data["Monetary"].iloc[0])

    c1, c2, c3 = st.columns(3)

    c1.metric("📅 Recency", recency)
    c2.metric("🛒 Frequency", frequency)
    c3.metric("💰 Monetary", f"${monetary:,.2f}")

    st.markdown("---")

    # -------------------------
    # RFM DISTRIBUTIONS
    # -------------------------

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            rfm,
            x="Recency",
            nbins=30,
            title="Recency Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.histogram(
            rfm,
            x="Monetary",
            nbins=30,
            title="Monetary Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # -------------------------
    # TOP CUSTOMERS
    # -------------------------

    st.subheader("🏆 Top 10 Customers")

    top_customers = (
        rfm.sort_values(
            "Monetary",
            ascending=False
        )
        .head(10)
    )

    fig = px.bar(
        top_customers,
        x="CustomerID",
        y="Monetary",
        title="Highest Spending Customers"
    )

    st.plotly_chart(fig, use_container_width=True)

    # -------------------------
    # RFM MODEL PREDICTION
    # -------------------------

    st.subheader("🤖 Customer Segment Prediction")

    if rfm_model is not None:

        try:

            prediction = rfm_model.predict(
                customer_data[[
                    "Recency",
                    "Frequency",
                    "Monetary"
                ]]
            )[0]

            st.success(f"Predicted Segment : {prediction}")

        except Exception as e:

            st.warning(
                "RFM model loaded but input features do not match the model."
            )

            st.code(str(e))

    else:

        st.error("RFM model not loaded.")

    st.markdown("---")

    # -------------------------
    # CHURN PREDICTION
    # -------------------------

    st.subheader("⚠ Customer Churn Prediction")

    if churn_model is not None:

        try:

            churn = churn_model.predict(
                customer_data[[
                    "Recency",
                    "Frequency",
                    "Monetary"
                ]]
            )[0]

            if churn == 1:
                st.error("⚠ High Churn Risk")
            else:
                st.success("✅ Customer Likely to Stay")

        except Exception as e:

            st.warning(
                "Churn model loaded but input features do not match the model."
            )

            st.code(str(e))

    else:

        st.error("Churn model not loaded.")

    st.markdown("---")

    st.subheader("📋 Customer Details")

    st.dataframe(customer_data, use_container_width=True)

    csv = customer_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Customer Data",
        csv,
        "customer_details.csv",
        "text/csv"
    )
# ==========================================
# FORECAST DASHBOARD
# ==========================================

elif page == "📈 Forecast Dashboard":

    st.title("📈 Demand Forecast Dashboard")
    st.markdown("Predict future sales using the trained forecasting model.")

    st.markdown("---")

    # Daily Sales Data
    daily_sales = (
        df.groupby("InvoiceDate")["TotalAmount"]
        .sum()
        .reset_index()
        .sort_values("InvoiceDate")
    )

    # Historical Sales Chart
    st.subheader("📊 Historical Sales")

    fig = px.line(
        daily_sales,
        x="InvoiceDate",
        y="TotalAmount",
        title="Historical Daily Sales"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Forecast Input
    st.subheader("🔮 Future Sales Prediction")

    future_days = st.slider(
        "Select Number of Days",
        min_value=1,
        max_value=30,
        value=7
    )

    if st.button("Predict Forecast"):

        if forecast_model is not None:

            try:

                predictions = []

                last_day = len(daily_sales)

                for i in range(future_days):

                    pred = forecast_model.predict([[last_day + i]])[0]

                    predictions.append(pred)

                future_dates = pd.date_range(
                    start=daily_sales["InvoiceDate"].max() + pd.Timedelta(days=1),
                    periods=future_days
                )

                forecast_df = pd.DataFrame({
                    "Date": future_dates,
                    "Predicted Sales": predictions
                })

                st.success("Forecast generated successfully!")

                st.dataframe(
                    forecast_df,
                    use_container_width=True
                )

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=daily_sales["InvoiceDate"],
                        y=daily_sales["TotalAmount"],
                        mode="lines",
                        name="Historical Sales"
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=forecast_df["Date"],
                        y=forecast_df["Predicted Sales"],
                        mode="lines+markers",
                        name="Forecast"
                    )
                )

                fig.update_layout(
                    title="Historical vs Forecast Sales",
                    xaxis_title="Date",
                    yaxis_title="Sales"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                csv = forecast_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "📥 Download Forecast",
                    csv,
                    "forecast.csv",
                    "text/csv"
                )

            except Exception as e:

                st.error(
                    "Forecast model loaded successfully, but its input format doesn't match this dashboard."
                )

                st.code(str(e))

        else:

            st.error("Forecast model not loaded.")

    st.markdown("---")

    st.subheader("📌 Forecast Insights")

    st.info("""
    • Forecast future demand

    • Assist inventory planning

    • Prevent stock shortages

    • Reduce overstocking

    • Improve purchasing decisions

    • Support business growth
    """)
# ==========================================
# INVENTORY DASHBOARD
# ==========================================

elif page == "📦 Inventory Dashboard":

    st.title("📦 Inventory Optimization Dashboard")
    st.markdown("Optimize inventory using sales trends and demand analysis.")

    st.markdown("---")

    # ===========================
    # PRODUCT SUMMARY
    # ===========================

    inventory = (
        df.groupby(["StockCode", "Description"])
        .agg(
            Total_Quantity=("Quantity", "sum"),
            Total_Sales=("TotalAmount", "sum"),
            Orders=("InvoiceNo", "nunique")
        )
        .reset_index()
    )

    inventory["Average_Demand"] = (
        inventory["Total_Quantity"] /
        inventory["Orders"].replace(0, 1)
    )

    inventory["Safety_Stock"] = (
        inventory["Average_Demand"] * 2
    ).round()

    inventory["Reorder_Level"] = (
        inventory["Average_Demand"] * 5
    ).round()

    inventory["Inventory_Status"] = np.where(
        inventory["Total_Quantity"] < inventory["Reorder_Level"],
        "Reorder Required",
        "Stock Available"
    )

    # ===========================
    # KPI CARDS
    # ===========================

    total_products = inventory.shape[0]

    reorder_products = (
        inventory["Inventory_Status"] == "Reorder Required"
    ).sum()

    available_products = (
        inventory["Inventory_Status"] == "Stock Available"
    ).sum()

    avg_stock = inventory["Total_Quantity"].mean()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("📦 Products", total_products)
    c2.metric("⚠ Reorder Needed", reorder_products)
    c3.metric("✅ Stock Available", available_products)
    c4.metric("📈 Avg Stock", f"{avg_stock:.0f}")

    st.markdown("---")

    # ===========================
    # PRODUCT SELECTOR
    # ===========================

    product = st.selectbox(
        "Select Product",
        inventory["Description"]
    )

    selected = inventory[
        inventory["Description"] == product
    ]

    st.subheader("📋 Product Details")

    st.dataframe(
        selected,
        use_container_width=True
    )

    st.markdown("---")

    # ===========================
    # INVENTORY STATUS CHART
    # ===========================

    status = (
        inventory["Inventory_Status"]
        .value_counts()
        .reset_index()
    )

    status.columns = [
        "Status",
        "Count"
    ]

    fig = px.pie(
        status,
        names="Status",
        values="Count",
        title="Inventory Status"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ===========================
    # TOP DEMANDED PRODUCTS
    # ===========================

    top_products = (
        inventory
        .sort_values(
            "Total_Quantity",
            ascending=False
        )
        .head(10)
    )

    fig = px.bar(
        top_products,
        x="Description",
        y="Total_Quantity",
        title="Top 10 High Demand Products"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ===========================
    # ABC ANALYSIS
    # ===========================

    inventory = inventory.sort_values(
        "Total_Sales",
        ascending=False
    )

    inventory["Cumulative"] = (
        inventory["Total_Sales"].cumsum() /
        inventory["Total_Sales"].sum()
    )

    inventory["ABC"] = np.where(
        inventory["Cumulative"] <= 0.80,
        "A",
        np.where(
            inventory["Cumulative"] <= 0.95,
            "B",
            "C"
        )
    )

    st.subheader("📊 ABC Analysis")

    abc = (
        inventory["ABC"]
        .value_counts()
        .reset_index()
    )

    abc.columns = [
        "Category",
        "Products"
    ]

    fig = px.bar(
        abc,
        x="Category",
        y="Products",
        title="ABC Inventory Classification"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # INVENTORY TABLE


    st.subheader("📦 Inventory Summary")

    st.dataframe(
        inventory,
        use_container_width=True
    )

    csv = inventory.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "📥 Download Inventory Report",
        csv,
        "inventory_report.csv",
        "text/csv"
    )

    st.markdown("---")

    st.success("Inventory optimization completed successfully!")