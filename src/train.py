import os
import pickle
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.metrics import silhouette_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "Data", "clean", "Cleaned_Data_Merchant_Level_2.parquet")
MODEL_DIR = os.path.join(BASE_DIR, "models")
METADATA_DIR = os.path.join(BASE_DIR, "metadata")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(METADATA_DIR, exist_ok=True)

df = pd.read_parquet(DATA_PATH)

# =========================
# FEATURES (18 columns)
# =========================
FEATURES = [
    "total_spend", "avg_trx_value", "max_trx_value", "spend_std",
    "trx_count", "trx_per_merchant", "recency_min", "recency_mean",
    "activity_span", "unique_merchants", "unique_categories",
    "merchant_diversity_ratio", "top_category_share", "top_3_category_share",
    "points_per_spend", "points_per_trx", "customer_age"
]

X = df[FEATURES].values

# =========================
# PIPELINE
# =========================
def build_pipeline(k):
    return Pipeline([
        ("scaling", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, random_state=42, n_init=10))
    ])

# =========================
# CROSS-VALIDATED SILHOUETTE
# =========================
kf = KFold(n_splits=5, shuffle=True, random_state=42)

k_values = range(2, 11)
scores = []

for k in k_values:
    fold_scores = []
    pipeline = build_pipeline(k)

    for train_idx, test_idx in kf.split(X):
        pipeline.fit(X[train_idx])
        labels = pipeline.predict(X[test_idx])
        fold_scores.append(silhouette_score(X[test_idx], labels))

    scores.append(np.mean(fold_scores))

best_k = k_values[np.argmax(scores)]

# =========================
# TRAIN FINAL MODEL
# =========================
final_pipeline = build_pipeline(best_k)
df["cluster"] = final_pipeline.fit_predict(X)

# =========================
# SAVE ARTIFACTS
# =========================
with open(os.path.join(MODEL_DIR, "cluster_pipeline.pkl"), "wb") as f:
    pickle.dump(final_pipeline, f)

df[["User_Id", "cluster"]].to_csv(
    os.path.join(METADATA_DIR, "user_clusters.csv"),
    index=False
)

print(f"Training finished. Best K = {best_k}")
