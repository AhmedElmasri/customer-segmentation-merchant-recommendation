import streamlit as st
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

clusters = pd.read_csv(os.path.join(BASE_DIR, "metadata", "user_clusters.csv"))
top_merchants = pd.read_csv(os.path.join(BASE_DIR, "metadata", "top_merchants_per_cluster.csv"))
user_merchants = pd.read_csv(os.path.join(BASE_DIR, "metadata", "user_merchants.csv"))

st.title("Customer Segmentation & Merchant Recommendation")

user_id = st.number_input("Enter User_Id", min_value=0, step=1)

def recommend_merchants(user_id, top_n=5):
    row = clusters[clusters["User_Id"] == user_id]
    if row.empty:
        return None, []

    cluster = int(row.iloc[0]["cluster"])
    used = set(user_merchants[user_merchants["User_Id"] == user_id]["Mer_Id"])

    recs = (
        top_merchants[top_merchants["cluster"] == cluster]
        .loc[lambda x: ~x["Mer_Id"].isin(used)]
        .sort_values("rank")
        .head(top_n)["Mer_Id"]
        .tolist()
    )
    return cluster, recs

if st.button("Get Recommendations"):
    cluster, recs = recommend_merchants(user_id)

    if cluster is None:
        st.error("User not found")
    else:
        st.success(f"Cluster: {cluster}")
        st.write("Recommended Merchants:")
        st.write(recs)
