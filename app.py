# ==========================================================
# Credit Card Customer Segmentation Dashboard
# app.py
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Credit Card Customer Segmentation",
    page_icon="💳",
    layout="wide"
)

# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data
def load_data():
    return pd.read_csv("models/clustered_customers.csv")


@st.cache_data
def load_profiles():
    return pd.read_csv("models/cluster_profiles.csv")


@st.cache_data
def load_elbow():
    return pd.read_csv("models/elbow_data.csv")


@st.cache_resource
def load_models():

    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open("models/kmeans.pkl", "rb") as f:
        kmeans = pickle.load(f)

    with open("models/pca.pkl", "rb") as f:
        pca = pickle.load(f)

    return scaler, kmeans, pca


df = load_data()
cluster_profiles = load_profiles()
elbow_df = load_elbow()

scaler, kmeans, pca = load_models()

# ==========================================================
# CUSTOMER SEGMENTS
# ==========================================================

segment_names = {
    0: "💎 High Value Customers",
    1: "🛍️ Frequent Shoppers",
    2: "💳 Credit Heavy Users",
    3: "📉 Low Activity Customers"
}

segment_desc = {
    0: """
    High balance customers with large credit limits,
    strong spending behavior and premium value.
    """,

    1: """
    Customers who purchase frequently and actively
    use cards for transactions.
    """,

    2: """
    Heavy users of credit facilities and cash advances.
    """,

    3: """
    Low spending customers with limited activity.
    """
}

# ==========================================================
# HEADER
# ==========================================================

st.title("💳 Credit Card Customer Segmentation Dashboard")
st.markdown(
    "### 🚀 K-Means Clustering | PCA Visualization | Customer Segments"
)

# ==========================================================
# KPI SECTION
# ==========================================================

total_customers = len(df)
total_clusters = df["Cluster"].nunique()
avg_balance = round(df["BALANCE"].mean(), 2)
avg_credit = round(df["CREDIT_LIMIT"].mean(), 2)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "👥 Customers",
    f"{total_customers:,}"
)

col2.metric(
    "🎯 Clusters",
    total_clusters
)

col3.metric(
    "💰 Avg Balance",
    f"{avg_balance:,.0f}"
)

col4.metric(
    "💳 Avg Credit Limit",
    f"{avg_credit:,.0f}"
)

st.divider()

# ==========================================================
# ROW 1
# ==========================================================

col1, col2 = st.columns(2)

# ==========================================================
# ELBOW METHOD
# ==========================================================

with col1:

    st.subheader("📉 Elbow Method")

    fig = px.line(
        elbow_df,
        x="K",
        y="WCSS",
        markers=True
    )

    fig.update_layout(
        height=350,
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=20
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ==========================================================
# CLUSTER DISTRIBUTION
# ==========================================================

with col2:

    st.subheader("📊 Cluster Distribution")

    cluster_count = (
        df["Cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_count.columns = ["Cluster", "Count"]

    cluster_count["Segment"] = (
        cluster_count["Cluster"]
        .map(segment_names)
    )

    fig = px.bar(
        cluster_count,
        x="Segment",
        y="Count"
    )

    fig.update_layout(
        height=350,
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=20
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

st.divider()

# ==========================================================
# PCA VISUALIZATION
# ==========================================================

st.subheader("📌 PCA Cluster Visualization")

df["Segment"] = (
    df["Cluster"]
    .map(segment_names)
)

fig = px.scatter(
    df,
    x="PCA1",
    y="PCA2",
    color="Segment",
    hover_data=["BALANCE", "PURCHASES"],
)

fig.update_layout(
    height=450
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()

# ==========================================================
# SEGMENT INSIGHTS
# ==========================================================

st.subheader("💎 Customer Segment Insights")

cols = st.columns(4)

for idx in range(4):

    with cols[idx]:

        st.markdown(
            f"""
            ### {segment_names[idx]}
            {segment_desc[idx]}
            """
        )

st.divider()

# ==========================================================
# CLUSTER PROFILE ANALYSIS
# ==========================================================

st.subheader("📋 Cluster-wise Mean Analysis")

display_df = cluster_profiles.copy()

st.dataframe(
    display_df,
    use_container_width=True,
    height=300
)

st.divider()

# ==========================================================
# NEW CUSTOMER PREDICTION
# ==========================================================

st.subheader("👤 Predict Customer Segment")

with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        BALANCE = st.number_input(
            "BALANCE",
            value=1000.0
        )

        BALANCE_FREQUENCY = st.number_input(
            "BALANCE_FREQUENCY",
            value=1.0
        )

        PURCHASES = st.number_input(
            "PURCHASES",
            value=500.0
        )

        ONEOFF_PURCHASES = st.number_input(
            "ONEOFF_PURCHASES",
            value=100.0
        )

        INSTALLMENTS_PURCHASES = st.number_input(
            "INSTALLMENTS_PURCHASES",
            value=100.0
        )

        CASH_ADVANCE = st.number_input(
            "CASH_ADVANCE",
            value=0.0
        )

    with col2:

        PURCHASES_FREQUENCY = st.number_input(
            "PURCHASES_FREQUENCY",
            value=0.5
        )

        ONEOFF_PURCHASES_FREQUENCY = st.number_input(
            "ONEOFF_PURCHASES_FREQUENCY",
            value=0.3
        )

        PURCHASES_INSTALLMENTS_FREQUENCY = st.number_input(
            "PURCHASES_INSTALLMENTS_FREQUENCY",
            value=0.3
        )

        CASH_ADVANCE_FREQUENCY = st.number_input(
            "CASH_ADVANCE_FREQUENCY",
            value=0.1
        )

        CASH_ADVANCE_TRX = st.number_input(
            "CASH_ADVANCE_TRX",
            value=0.0
        )

        PURCHASES_TRX = st.number_input(
            "PURCHASES_TRX",
            value=10.0
        )

    with col3:

        CREDIT_LIMIT = st.number_input(
            "CREDIT_LIMIT",
            value=3000.0
        )

        PAYMENTS = st.number_input(
            "PAYMENTS",
            value=1000.0
        )

        MINIMUM_PAYMENTS = st.number_input(
            "MINIMUM_PAYMENTS",
            value=500.0
        )

        PRC_FULL_PAYMENT = st.number_input(
            "PRC_FULL_PAYMENT",
            value=0.1
        )

        TENURE = st.number_input(
            "TENURE",
            value=12.0
        )

    predict_btn = st.form_submit_button(
        "🚀 Predict Segment"
    )

# ==========================================================
# PREDICTION
# ==========================================================

if predict_btn:

    customer = np.array([[
        BALANCE,
        BALANCE_FREQUENCY,
        PURCHASES,
        ONEOFF_PURCHASES,
        INSTALLMENTS_PURCHASES,
        CASH_ADVANCE,
        PURCHASES_FREQUENCY,
        ONEOFF_PURCHASES_FREQUENCY,
        PURCHASES_INSTALLMENTS_FREQUENCY,
        CASH_ADVANCE_FREQUENCY,
        CASH_ADVANCE_TRX,
        PURCHASES_TRX,
        CREDIT_LIMIT,
        PAYMENTS,
        MINIMUM_PAYMENTS,
        PRC_FULL_PAYMENT,
        TENURE
    ]])

    scaled_customer = scaler.transform(customer)

    cluster = kmeans.predict(
        scaled_customer
    )[0]

    st.success(
        f"🎯 Predicted Segment: {segment_names[cluster]}"
    )

    st.info(
        segment_desc[cluster]
    )

    # PCA coordinates of new customer
    pca_point = pca.transform(scaled_customer)

    # Plot all customers first
    fig = px.scatter(
        df,
        x="PCA1",
        y="PCA2",
        color="Segment",
        title="📌 New Customer Position in Existing Clusters",
        opacity=0.6
        )

    # Add new customer
    fig.add_scatter(
        x=[pca_point[0][0]],
        y=[pca_point[0][1]],
        mode="markers",
        marker=dict(
        size=20,
        symbol="star",
        line=dict(width=2)
        ),
        name="⭐ New Customer"
    )

    fig.update_layout(
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown(
    """
    ### 🎓 AIML Project

    ✅ K-Means Clustering  
    ✅ StandardScaler  
    ✅ PCA Visualization  
    ✅ Customer Segmentation  
    ✅ Streamlit Deployment Ready
    """
)