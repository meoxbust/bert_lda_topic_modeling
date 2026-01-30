import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing.preprocessor import TextPreprocessor
from src.feature_extraction.tfidf import TFIDFExtractor
from src.feature_extraction.lda import LDAModel
from src.feature_extraction.bert_embeddings import BERTEmbedder
from src.fusion.feature_fusion import FeatureFusion
from src.dimensionality_reduction.umap_reducer import UMAPReducer
from src.clustering.kmeans import KMeansClusterer
from src.evaluation.coherence import compute_coherence
from src.pipelines.bert_lda_pipeline import BertLDAPipeline
from src.feature_extraction.tfidf import TFIDFExtractor

if __name__ == "__main__":
    # Load dataset using HuggingFace datasets (more reliable)
    try:
        from datasets import load_dataset
        print("Loading 20newsgroups from HuggingFace...")
        dataset = load_dataset("SetFit/20_newsgroups", split="train")
        docs = dataset["text"]
        print(f"Loaded {len(docs)} documents")
    except ImportError:
        print("HuggingFace datasets not installed. Trying sklearn...")
        from sklearn.datasets import fetch_20newsgroups
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context
        docs = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes")).data

    pre = TextPreprocessor()
    tfidf = TFIDFExtractor()
    lda = LDAModel(num_topics=10, alpha=0.01, beta=0.01, passes=10)
    bert = BERTEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    umap = UMAPReducer(n_neighbors=15, n_components=2, min_dist=0.1)
    clusterer = KMeansClusterer(k=5)

    pipeline = BertLDAPipeline(pre, tfidf, lda, bert, umap, clusterer)
    out = pipeline.run(docs)

    cv = compute_coherence(
        out["topics"],
        out["clean_docs"],
        out["dictionary"]
    )

    print("Coherence Score (CV): ", cv)