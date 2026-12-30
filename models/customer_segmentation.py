
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


def perform_customer_segmentation(data, n_clusters=5):

    # Check required columns
    required_columns = [
        "CustomerID",
        "InvoiceDate",
        "Revenue",
        "InvoiceNo"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"Missing required column: {column}")

    # Select required data
    df = data[required_columns].copy()

    # Remove missing customer IDs and invalid records
    df = df.dropna(
        subset=["CustomerID", "InvoiceDate", "Revenue", "InvoiceNo"]
    )

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    df["Revenue"] = pd.to_numeric(
        df["Revenue"], errors="coerce"
    )

    df = df.dropna(
        subset=["InvoiceDate", "Revenue"]
    )

    if df.empty:
        raise ValueError("No valid customer transactions found.")

    # Calculate reference date
    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    # Calculate RFM values
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x:
                 (reference_date - x.max()).days),

        Frequency=("InvoiceNo", "nunique"),

        Monetary=("Revenue", "sum")
    ).reset_index()

    # Remove customers with no positive monetary value
    rfm = rfm[rfm["Monetary"] > 0].copy()

    if len(rfm) < 2:
        raise ValueError(
            "At least two valid customers are required for clustering."
        )

    # Log transformation reduces the effect of extreme values
    features = rfm[["Recency", "Frequency", "Monetary"]].copy()

    features["Recency"] = np.log1p(features["Recency"])
    features["Frequency"] = np.log1p(features["Frequency"])
    features["Monetary"] = np.log1p(features["Monetary"])

    # Standardize the features
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    # Adjust cluster count if there are fewer customers
    actual_clusters = min(n_clusters, len(rfm))

    # K-Means clustering
    model = KMeans(
        n_clusters=actual_clusters,
        random_state=42,
        n_init=10
    )

    rfm["Cluster"] = model.fit_predict(scaled_features)

    # Create a combined customer value score.
    # Lower recency is better; higher frequency and monetary are better.
    rfm["CustomerScore"] = (
        rfm["Recency"].rank(pct=True, ascending=False)
        + rfm["Frequency"].rank(pct=True)
        + rfm["Monetary"].rank(pct=True)
    )

    # Rank clusters by their average customer score
    cluster_order = (
        rfm.groupby("Cluster")["CustomerScore"]
        .mean()
        .sort_values()
        .index.tolist()
    )

    segment_names = [
        "At Risk",
        "Needs Attention",
        "Potential Loyalists",
        "Loyal Customers",
        "Champions"
    ]

    # Assign segment names from lowest to highest score
    segment_mapping = {
        cluster: segment_names[
            round(
                i * (len(segment_names) - 1)
                / max(len(cluster_order) - 1, 1)
            )
        ]
        for i, cluster in enumerate(cluster_order)
    }

    rfm["Segment"] = rfm["Cluster"].map(segment_mapping)

    return rfm.sort_values(
        "CustomerScore", ascending=False
    ).reset_index(drop=True)
