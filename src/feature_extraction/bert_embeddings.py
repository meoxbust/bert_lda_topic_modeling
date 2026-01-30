from sentence_transformers import SentenceTransformer
import numpy as np

class BERTEmbedder:
    def __init__(self, model_name, normalize=True):
        self.model = SentenceTransformer(model_name)
        self.normalize = normalize
    
    def encode(self, documents, batch_size=32):
        embeddings = self.model.encode(
            documents,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize
        )
        return embeddings