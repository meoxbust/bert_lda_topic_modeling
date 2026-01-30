import numpy as np
from sklearn.preprocessing import StandardScaler

class FeatureFusion:
    def __init__(self, method="concatenate", normalize=True):
        self.method = method
        self.normalize = normalize
        self.scaler_lda = StandardScaler() if normalize else None
        self.scaler_bert = StandardScaler() if normalize else None
    
    def fuse(self, lda_features, bert_embeddings):
        """Fuse LDA and BERT features
        
        Args:
            lda_features: (n_docs, n_topics) - LDA topic distributions
            bert_embeddings: (n_docs, embed_dim) - BERT embeddings
        """
        if lda_features.shape[0] != bert_embeddings.shape[0]:
            raise ValueError("LDA and BERT must have same number of documents")
        
        # Normalize features if requested
        if self.normalize:
            lda_norm = self.scaler_lda.fit_transform(lda_features)
            bert_norm = self.scaler_bert.fit_transform(bert_embeddings)
        else:
            lda_norm = lda_features
            bert_norm = bert_embeddings
        
        if self.method == "concatenate":
            return np.hstack([lda_norm, bert_norm])
        elif self.method == "weighted":
            # Weight LDA more (common in papers)
            return np.hstack([lda_norm * 2.0, bert_norm])
        else:
            raise ValueError(f"Unknown fusion method: {self.method}")