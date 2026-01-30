from sklearn.cluster import KMeans

def elbow_scores(K, k_range):
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42)
        km.fit(X)
        scores[k] = km.inertia_
    return scores