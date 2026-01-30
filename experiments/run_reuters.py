"""BERT-LDA Topic Modeling on Reuters-21578 Dataset"""
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.reuters_loader import ReutersLoader
from src.preprocessing.preprocessor import TextPreprocessor
from src.feature_extraction.tfidf import TFIDFExtractor
from src.feature_extraction.lda import LDAModel
from src.feature_extraction.bert_embeddings import BERTEmbedder
from src.fusion.feature_fusion import FeatureFusion
from src.dimensionality_reduction.umap_reducer import UMAPReducer
from src.clustering.kmeans import KMeansClusterer
from src.evaluation.coherence import compute_coherence
from src.pipelines.bert_lda_pipeline import BertLDAPipeline

if __name__ == "__main__":
    print("=" * 70)
    print("BERT-LDA Topic Modeling on Reuters-21578")
    print("=" * 70)
    
    # Load Reuters-21578 dataset
    print("\n[1/6] Loading Reuters-21578 dataset...")
    loader = ReutersLoader(data_dir="../data/Reuters-21578", split_type="ModApte")
    
    # Load training data
    train_docs, train_topics, train_df = loader.load_data(subset="train", min_doc_length=100)
    
    # Use a subset for faster experimentation (remove this for full dataset)
    if len(train_docs) > 2000:
        print(f"Using subset of 2000 documents for faster experimentation...")
        train_docs = train_docs[:2000]
        train_topics = train_topics[:2000]
    
    print(f"Training documents: {len(train_docs)}")
    
    # Initialize components
    print("\n[2/6] Initializing pipeline components...")
    preprocessor = TextPreprocessor()
    tfidf = TFIDFExtractor(max_features=5000, min_df=3, max_df=0.9)
    
    # Determine number of topics based on unique topics in data
    all_topics = set()
    for topic_list in train_topics:
        all_topics.update(topic_list)
    all_topics.discard('')
    
    num_topics = min(20, len(all_topics))  # Use 20 topics or number of unique topics
    print(f"Number of topics to discover: {num_topics}")
    
    lda = LDAModel(
        num_topics=num_topics,
        alpha='auto',
        beta=0.1,
        passes=20
    )
    
    bert = BERTEmbedder("sentence-transformers/all-MiniLM-L6-v2", normalize=True)
    umap = UMAPReducer(n_neighbors=15, n_components=2, min_dist=0.1)
    clusterer = KMeansClusterer(k=num_topics)
    
    # Create pipeline
    pipeline = BertLDAPipeline(preprocessor, tfidf, lda, bert, umap, clusterer)
    
    print("\nPipeline configuration:")
    print(f"  - Preprocessor: Text cleaning + lemmatization")
    print(f"  - TF-IDF: max_features=5000, min_df=3, max_df=0.9")
    print(f"  - LDA: {num_topics} topics, alpha=auto, beta=0.1, passes=20")
    print(f"  - BERT: all-MiniLM-L6-v2 (normalized)")
    print(f"  - UMAP: n_neighbors=15, n_components=2")
    print(f"  - Clustering: K-means with k={num_topics}")
    
    # Run pipeline
    print("\n[3/6] Running BERT-LDA pipeline...")
    results = pipeline.run(train_docs)
    
    # Evaluate coherence
    print("\n[4/6] Evaluating topic coherence...")
    coherence_score = compute_coherence(
        results["topics"],
        results["clean_docs"],
        results["dictionary"]
    )
    
    # Analyze results
    print("\n[5/6] Analyzing results...")
    print(f"Discovered topics: {len(results['topics'])}")
    print(f"Unique clusters: {len(set(results['clusters']))}")
    print(f"Feature dimensions: LDA={results['lda_features'].shape[1]}, BERT={results['bert_embeddings'].shape[1]}")
    print(f"Fused features shape: {results['fused_features'].shape}")
    
    # Display top topics
    print("\n[6/6] Top discovered topics:")
    for i, topic_words in enumerate(results["topics"][:10]):  # Show first 10 topics
        print(f"Topic {i+1:2d}: {', '.join(topic_words[:8])}")
    
    # Final results
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"Dataset: Reuters-21578 (ModApte split)")
    print(f"Documents processed: {len(train_docs)}")
    print(f"Topics discovered: {len(results['topics'])}")
    print(f"Coherence Score (C_v): {coherence_score:.4f}")
    print(f"Vocabulary size: {len(results['dictionary'])}")
    print("=" * 70)
    
    # Save results (optional)
    print(f"\nResults saved in pipeline output dictionary")
    print("Available keys:", list(results.keys()))