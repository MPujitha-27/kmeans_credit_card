"""
=========================================================
Credit Card Customer Segmentation using K-Means Clustering
=========================================================

This script:

1. Loads CC_GENERAL.csv
2. Handles missing values
3. Removes CUST_ID
4. Scales features using StandardScaler
5. Finds optimal K using Elbow Method
6. Trains KMeans model
7. Performs PCA for visualization
8. Saves:
      - kmeans.pkl
      - scaler.pkl
      - pca.pkl
      - cluster_profiles.csv
=========================================================
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")


# =====================================================
# Paths
# =====================================================

DATA_PATH = r"C:\Users\kopur\OneDrive\Desktop\TekWorks\ML revision\kmeans_credit_card\data\CC GENERAL.csv"

MODEL_DIR = "../models"

os.makedirs(MODEL_DIR, exist_ok=True)


# =====================================================
# Load Dataset
# =====================================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset Shape: {df.shape}")


# =====================================================
# Data Cleaning
# =====================================================

print("Cleaning data...")
# Remove Customer ID
if "CUST_ID" in df.columns:
    df.drop("CUST_ID", axis=1, inplace=True)

# Replace inf values with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Fill missing values
for col in df.columns:
    df[col] = df[col].fillna(df[col].median())

# Final safety check
df.fillna(0, inplace=True)

print("Missing values handled.")

print("Total Missing Values:", df.isnull().sum().sum())


# =====================================================
# Feature Matrix
# =====================================================

X = df.copy()


# =====================================================
# Feature Scaling
# =====================================================

print("Applying StandardScaler...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Scaling completed.")


# =====================================================
# Elbow Method
# =====================================================

print("Calculating Elbow Method...")

wcss = []

for k in range(2, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

print("Elbow calculation completed.")


# =====================================================
# Final KMeans Model
# =====================================================

# Based on EDA
OPTIMAL_CLUSTERS = 4

print(f"Training KMeans with K={OPTIMAL_CLUSTERS}")

kmeans = KMeans(
    n_clusters=OPTIMAL_CLUSTERS,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

print("KMeans training completed.")


# =====================================================
# PCA
# =====================================================

print("Applying PCA...")

pca = PCA(n_components=2, random_state=42)

X_pca = pca.fit_transform(X_scaled)

df["PCA1"] = X_pca[:, 0]
df["PCA2"] = X_pca[:, 1]

print(
    f"Explained Variance Ratio: "
    f"{pca.explained_variance_ratio_.sum():.2%}"
)


# =====================================================
# Cluster Profiles
# =====================================================

cluster_profile = (
    df.groupby("Cluster")
    .mean(numeric_only=True)
    .round(2)
)

cluster_profile.to_csv(
    os.path.join(MODEL_DIR, "cluster_profiles.csv")
)

print("\nCluster Profiles:")
print(cluster_profile)


# =====================================================
# Save Models
# =====================================================

print("\nSaving models...")

with open(
    os.path.join(MODEL_DIR, "scaler.pkl"),
    "wb"
) as file:
    pickle.dump(scaler, file)

with open(
    os.path.join(MODEL_DIR, "kmeans.pkl"),
    "wb"
) as file:
    pickle.dump(kmeans, file)

with open(
    os.path.join(MODEL_DIR, "pca.pkl"),
    "wb"
) as file:
    pickle.dump(pca, file)

print("Models saved successfully.")


# =====================================================
# Save Clustered Dataset
# =====================================================

df.to_csv(
    os.path.join(MODEL_DIR, "clustered_customers.csv"),
    index=False
)

print("Clustered dataset saved.")


# =====================================================
# Cluster Summary
# =====================================================

print("\nCluster Distribution:")

print(df["Cluster"].value_counts())


# =====================================================
# Cluster Naming
# =====================================================

cluster_names = {
    0: "💎 High Value Customers",
    1: "🛍️ Frequent Shoppers",
    2: "💳 Credit Heavy Users",
    3: "📉 Low Activity Customers"
}

print("\nCustomer Segments")

for cluster, name in cluster_names.items():

    count = (df["Cluster"] == cluster).sum()

    print(
        f"Cluster {cluster}: "
        f"{name} ({count} customers)"
    )


print("\nTraining Completed Successfully!")
print("=" * 60)
# Save elbow values
elbow_df = pd.DataFrame({
    "K": range(2, 11),
    "WCSS": wcss
})

elbow_df.to_csv(
    os.path.join(MODEL_DIR, "elbow_data.csv"),
    index=False
)