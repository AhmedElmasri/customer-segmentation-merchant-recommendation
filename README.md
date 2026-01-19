
# Customer Segmentation & Merchant Recommendation System

## Project Overview
This project builds a **customer segmentation system** using **unsupervised machine learning (KMeans clustering)** and leverages the resulting segments to generate **merchant recommendations**.
The solution is designed as an end-to-end pipeline, from feature engineering to model training, evaluation, inference, and deployment via a **Streamlit web application**.

The system clusters customers based on transactional behavior and recommends top merchants within each cluster, excluding merchants already used by the customer.

---

## Objectives
- Segment customers based on behavioral and transactional features
- Ensure robust clustering using pipelines and cross-validated evaluation
- Generate cluster-based merchant recommendations
- Provide a simple web interface for inference and recommendations

---

## Project Structure
```
project/
│
├── Data/
│   └── clean/
│       └── Cleaned_Data_Merchant_Level_2.parquet
│
├── models/
│   └── cluster_pipeline.pkl
│
├── metadata/
│   ├── user_clusters.csv
│   ├── top_merchants_per_cluster.csv
│   └── user_merchants.csv
│
├── src/
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── preprocessing.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

## Feature Engineering
Each customer is represented by **18 engineered features**, capturing spending, frequency, recency, diversity, and reward behavior:

- total_spend
- avg_trx_value
- max_trx_value
- spend_std
- trx_count
- trx_per_merchant
- recency_min
- recency_mean
- activity_span
- unique_merchants
- unique_categories
- merchant_diversity_ratio
- top_category_share
- top_3_category_share
- points_per_spend
- points_per_trx
- customer_age

---

## Modeling Approach

### Pipeline
A **Scikit-learn Pipeline** is used to ensure clean and reproducible preprocessing:
- StandardScaler
- KMeans clustering

### Model Selection
- The number of clusters (**K**) is selected using **cross-validated silhouette score**
- 5-fold cross-validation is applied to assess clustering stability
- Only K is tuned to preserve interpretability

---

## Evaluation
Clustering quality is evaluated using:
- Silhouette Score
- Cross-validated stability across folds

---

## Merchant Recommendation Logic
1. Assign each user to a cluster
2. Aggregate merchant spend per cluster
3. Rank merchants within each cluster
4. Recommend top merchants not previously used by the user

---

## Web Application (Streamlit)
The Streamlit app allows users to:
- Enter a User_Id
- View the assigned customer cluster
- Receive recommended merchant IDs

### Run the App
```bash
streamlit run app.py
```

---

## Installation
```bash
pip install -r requirements.txt
```
