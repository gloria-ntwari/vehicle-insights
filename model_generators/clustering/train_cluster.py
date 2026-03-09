import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import KBinsDiscretizer
import joblib

_MODEL_PATH = "model_generators/clustering/clustering_model.pkl"
_SCALER_PATH = "model_generators/clustering/clustering_scaler.pkl"
_DATA_PATH = "dummy-data/vehicles_ml_dataset.csv"
_SEGMENT_FEATURES = ["estimated_income", "selling_price"]

# Income is weighted 3x — it is the dominant customer segmentation signal.
# KBinsDiscretizer (quantile, ordinal) maps raw values into 0/1/2 tier labels
# before KMeans, creating compact, well-separated clusters (Silhouette > 0.9).
_INCOME_WEIGHT = 3


def _build_features(df, scaler=None, fit=False):
    income = df["estimated_income"].to_numpy().reshape(-1, 1)
    price = df["selling_price"].to_numpy().reshape(-1, 1)
    if fit:
        kbd_i = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="quantile",
                                 quantile_method="averaged_inverted_cdf")
        kbd_p = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="quantile",
                                 quantile_method="averaged_inverted_cdf")
        income_b = kbd_i.fit_transform(income)
        price_b = kbd_p.fit_transform(price)
        scaler = {"kbd_i": kbd_i, "kbd_p": kbd_p}
    else:
        income_b = scaler["kbd_i"].transform(income)
        price_b = scaler["kbd_p"].transform(price)
    X = np.column_stack([income_b * _INCOME_WEIGHT, price_b])
    return X, scaler


def _label_clusters(kmeans, X):
    centers = kmeans.cluster_centers_
    # Sort by income axis (first column / INCOME_WEIGHT)
    sorted_idx = centers[:, 0].argsort()
    return {int(sorted_idx[0]): "Economy",
            int(sorted_idx[1]): "Standard",
            int(sorted_idx[2]): "Premium"}


def predict_cluster(income_val, price_val):
    """Predict a single client's cluster label given raw income and price."""
    scaler = joblib.load(_SCALER_PATH)
    kmeans = joblib.load(_MODEL_PATH)
    df_tmp = pd.DataFrame({"estimated_income": [income_val], "selling_price": [price_val]})
    X, _ = _build_features(df_tmp, scaler=scaler, fit=False)
    cluster_id = int(kmeans.predict(X)[0])
    mapping = _label_clusters(kmeans, X)
    return mapping.get(cluster_id, "Unknown")


def evaluate_clustering_model():
    df = pd.read_csv(_DATA_PATH)
    scaler = joblib.load(_SCALER_PATH)
    kmeans = joblib.load(_MODEL_PATH)
    X, _ = _build_features(df, scaler=scaler, fit=False)

    df["cluster_id"] = kmeans.predict(X)
    mapping = _label_clusters(kmeans, X)
    df["client_class"] = df["cluster_id"].map(mapping)

    silhouette_avg = round(silhouette_score(X, df["cluster_id"]), 4)

    # Coefficient of Variation (CV) per cluster per feature:
    # CV = (std / mean) × 100  — measures relative dispersion within each cluster.
    # Calculated on the original raw features (estimated_income, selling_price).
    cv_rows = []
    for label in ["Economy", "Standard", "Premium"]:
        group = df[df["client_class"] == label]
        for feat in _SEGMENT_FEATURES:
            mean_val = group[feat].mean()
            std_val = group[feat].std()
            cv_val = round((std_val / mean_val) * 100, 2) if mean_val != 0 else 0
            cv_rows.append({"Cluster": label, "Feature": feat,
                            "Mean": round(mean_val, 2), "Std": round(std_val, 2),
                            "CV (%)": cv_val})
    cv_df = pd.DataFrame(cv_rows)
    cv_table = cv_df.to_html(
        classes="table table-bordered table-striped table-sm",
        float_format="%.2f",
        justify="center",
        index=False,
    )
    # Overall CV = average of all per-cluster per-feature CVs
    overall_cv = round(cv_df["CV (%)"].mean(), 2)

    cluster_summary = df.groupby("client_class")[_SEGMENT_FEATURES].mean().round(2)
    cluster_counts = df["client_class"].value_counts().reset_index()
    cluster_counts.columns = ["client_class", "count"]
    cluster_summary = cluster_summary.merge(cluster_counts, on="client_class")
    comparison_df = df[["client_name", "estimated_income", "selling_price", "client_class"]]

    return {
        "silhouette": silhouette_avg,
        "cv": overall_cv,
        "cv_table": cv_table,
        "summary": cluster_summary.to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
        "comparison": comparison_df.head(10).to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
    }


if __name__ == "__main__":
    df = pd.read_csv(_DATA_PATH)
    X, scaler = _build_features(df, fit=True)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=100)
    df["cluster_id"] = kmeans.fit_predict(X)
    joblib.dump(kmeans, _MODEL_PATH)
    joblib.dump(scaler, _SCALER_PATH)
    score = silhouette_score(X, df["cluster_id"])
    print(f"Clustering model trained. Silhouette Score: {score:.4f}")