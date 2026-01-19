from sklearn.metrics import silhouette_score

def evaluate(X, labels):
    return {
        "silhouette_score": silhouette_score(X, labels)
    }
