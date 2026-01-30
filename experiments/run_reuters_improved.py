"""BERT-LDA Topic Modeling on Reuters-21578 Dataset - IMPROVED VERSION

This version addresses the low coherence score issues by:
1. Using the FULL training dataset (9603 docs instead of 2000)
2. Increasing number of topics to 50 (more appropriate for Reuters)
3. Using better LDA hyperparameters (alpha=0.01, beta=0.01, passes=50)
4. Increasing TF-IDF vocabulary size to 10000
5. Adjusting min_df and max_df for better filtering
"""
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
    print("BERT-LDA Topic Modeling on Reuters-21578 (IMPROVED)")
    print("=" * 70)
    
    # Load Reuters-21578 dataset
    print("\n[1/6] Loading Reuters-21578 dataset...")
    loader = ReutersLoader(data_dir="data/Reuters-21578", split_type="ModApte")
    
    # Load FULL training data (not just 2000 docs)
    train_docs, train_topics, train_df = loader.load_data(subset="train", min_doc_length=50)
    
    print(f"Training documents: {len(train_docs)}")
    
    # Determine number of topics
    all_topics = set()
    for topic_list in train_topics:
        all_topics.update(topic_list)
    all_topics.discard('')
    
    # Use 50 topics (standard for Reuters in literature)
    num_topics = 50
    print(f"Number of topics to discover: {num_topics}")
    print(f"(Dataset has {len(all_topics)} unique ground-truth topics)")
    
    # Initialize components with IMPROVED parameters
    print("\n[2/6] Initializing pipeline components...")
    preprocessor = TextPreprocessor()
    
    # IMPROVED: Larger vocabulary, better filtering
    tfidf = TFIDFExtractor(
        max_features=10000,  # Increased from 5000
        min_df=5,            # Increased from 3 (more robust)
        max_df=0.85          # Decreased from 0.9 (remove more common words)
    )
    
    # IMPROVED: Better LDA hyperparameters
    lda = LDAModel(
        num_topics=num_topics,
        alpha=0.01,          # Changed from 'auto' to 0.01 (standard)
        beta=0.01,           # Changed from 0.1 to 0.01 (standard)
        passes=50            # Increased from 20 to 50 (more iterations)
    )
    
    bert = BERTEmbedder("sentence-transformers/all-MiniLM-L6-v2", normalize=True)
    umap = UMAPReducer(n_neighbors=15, n_components=2, min_dist=0.1)
    clusterer = KMeansClusterer(k=5)
    
    # Create pipeline
    pipeline = BertLDAPipeline(preprocessor, tfidf, lda, bert, umap, clusterer)
    
    print("\nPipeline configuration:")
    print(f"  - Preprocessor: Text cleaning + lemmatization")
    print(f"  - TF-IDF: max_features=10000, min_df=5, max_df=0.85")
    print(f"  - LDA: {num_topics} topics, alpha=0.01, beta=0.01, passes=50")
    print(f"  - BERT: all-MiniLM-L6-v2 (normalized)")
    print(f"  - UMAP: n_neighbors=15, n_components=2")
    print(f"  - Clustering: K-means with k={num_topics}")
    
    # Run pipeline
    print("\n[3/6] Running BERT-LDA pipeline...")
    print("(This will take longer with the full dataset - be patient!)")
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
    for i, topic_words in enumerate(results["topics"][:15]):  # Show first 15 topics
        print(f"Topic {i+1:2d}: {', '.join(topic_words[:10])}")
    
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
    
    print("\n" + "=" * 70)
    print("COMPARISON WITH YOUR PREVIOUS RESULTS")
    print("=" * 70)
    print("Previous:")
    print("  - Documents: 2000")
    print("  - Topics: 10")
    print("  - Coherence: 0.4760")
    print("  - Vocabulary: 4461")
    print("\nImproved:")
    print(f"  - Documents: {len(train_docs)}")
    print(f"  - Topics: {len(results['topics'])}")
    print(f"  - Coherence: {coherence_score:.4f}")
    print(f"  - Vocabulary: {len(results['dictionary'])}")
    print("=" * 70)
    
    # Save results (optional)
    print(f"\nResults saved in pipeline output dictionary")
    print("Available keys:", list(results.keys()))
