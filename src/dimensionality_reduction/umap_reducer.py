import umap

class UMAPReducer:
    def __init__(self, **kwargs):
        self.reducer = umap.UMAP(**kwargs)
    
    def fit_transform(self, X):
        return self.reducer.fit_transform(X)

