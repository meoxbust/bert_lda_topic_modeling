"""Tuned version with better hyperparameters matching typical paper settings"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing.preprocessor import TextPreprocessor
from src.feature_extraction.lda import LDAModel
from src.feature_extraction.bert_embeddings import BERTEmbedder
from src.fusion.feature_fusion import FeatureFusion
from src.dimensionality_reduction.umap_reducer import UMAPReducer
from src.clustering.kmeans import KMeansClusterer
from src.evaluation.coherence import compute_coherence
from src.pipelines.bert_lda_pipeline import BertLDAPipeline

if __name__ == "__main__":
    from datasets import load_dataset
    
    print("=" * 60)
    print("BERT-LDA Topic Modeling (Tuned)")
    print("=" * 60)
    
    print("\nLoading 20newsgroups dataset...")
    dataset = load_dataset("SetFit/20_newsgroups", split="train")
    docs = dataset["text"][:2000]  # Use subset for faster testing
    print(f"Loaded {len(docs)} documents")
    
    print("\nInitializing components with tuned hyperparameters...")
    pre = TextPreprocessor()
    
    # Tuned LDA parameters
    lda = LDAModel(
        num_topics=20,      # Try 20 topics instead of 10
        alpha='auto',       # Auto-tune alpha
        beta=0.1,          # Higher beta for less sparse topics
        passes=50          # More passes for better convergence
    )
    
    bert = BERTEmbedder("sentence-transformers/all-MiniLM-L6-v2", normalize=True)
    umap = UMAPReducer(n_neighbors=15, n_components=2, min_dist=0.1)
    clusterer = KMeansClusterer(k=20)  # Match number of topics
    
    pipeline = BertLDAPipeline(pre, None, lda, bert, umap, clusterer)
    
    print("\nRunning pipeline...")
    out = pipeline.run(docs)
    
    print("\nEvaluating coherence...")
    cv = compute_coherence(
        out["topics"],
        out["clean_docs"],
        out["dictionary"]
    )
    
    print("\n" + "=" * 60)
    print(f"Coherence Score (C_v): {cv:.4f}")
    print(f"Number of topics: {len(out['topics'])}")
    print(f"Number of clusters: {len(set(out['clusters']))}")
    print("=" * 60)
    
    print("\nSample topics:")
    for i, topic in enumerate(out["topics"][:3]):
        print(f"Topic {i}: {', '.join(topic[:10])}")
