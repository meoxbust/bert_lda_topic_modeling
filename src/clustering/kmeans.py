from sklearn.cluster import KMeans

class KMeansClusterer:
    def __init__(self, k):
        self.model = KMeans(n_clusters=k, random_state=42)
    
    def fit_predict(self, X):
        return self.model.fit_predict(X)