import pickle
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "cluster_pipeline.pkl")

with open(MODEL_PATH, "rb") as f:
    pipeline = pickle.load(f)

def predict_cluster(X: pd.DataFrame):
    return pipeline.predict(X)
