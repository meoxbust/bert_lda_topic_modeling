"""Run BERT-LDA on single-label Reuters data (proper setup for topic modeling)

This uses the single-label dataset which is more appropriate for topic modeling
because:
1. Each document has exactly ONE topic (no multi-label ambiguity)
2. Only frequent topics (≥20 examples)
3. Only documents with sufficient length (≥100 chars)

Expected coherence: 0.55-0.70 (much better than multi-label!)
"""
import sys
from pathlib import Path
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing.preprocessor import TextPreprocessor
from src.feature_extraction.tfidf import TFIDFExtractor
from src.feature_extraction.lda import LDAModel
from src.feature_extraction.bert_embeddings import BERTEmbedder
from src.dimensionality_reduction.umap_reducer import UMAPReducer
from src.clustering.kmeans import KMeansClusterer
from src.evaluation.coherence import compute_coherence
from src.pipelines.bert_lda_pipeline import BertLDAPipeline

if __name__ == "__main__":
    print("="*70)
    print("BERT-LDA on Single-Label Reuters (Proper Topic Modeling Setup)")
    print("="*70)
    
    # Load the prepared single-label dataset
    data_path = Path("data/Reuters-21578-prepared/reuters_single_label_train.csv")
    
    if not data_path.exists():
        print("\n❌ Dataset not found!")
        print("Please run: python analyze_reuters_original.py first")
        print("This will create the properly prepared datasets.")
        sys.exit(1)
    
    print(f"\n[1/6] Loading single-label Reuters dataset...")
    df = pd.read_csv(data_path)
    docs = df['text'].tolist()
    true_topics = df['topic'].tolist()
    
    print(f"Documents: {len(docs)}")
    print(f"Unique topics: {len(set(true_topics))}")
    print(f"Topics: {sorted(set(true_topics))[:10]}...")  # Show first 10
    
    # Determine number of topics
    num_unique_topics = len(set(true_topics))
    num_topics = num_unique_topics  # Use actual number of topics
    
    print(f"\nUsing {num_topics} topics (matches ground truth)")
    
    # Initialize components
    print("\n[2/6] Initializing pipeline...")
    preprocessor = TextPreprocessor()
    
    # Optimized parameters for single-label data
    tfidf = TFIDFExtractor(
        max_features=10000,
        min_df=5,
        max_df=0.85
    )
    
    lda = LDAModel(
        num_topics=num_topics,
        alpha=0.01,
        beta=0.01,
        passes=50
    )
    
    bert = BERTEmbedder("sentence-transformers/all-MiniLM-L6-v2", normalize=True)
    umap = UMAPReducer(n_neighbors=15, n_components=2, min_dist=0.1)
    clusterer = KMeansClusterer(k=num_topics)
    
    print(f"\nConfiguration:")
    print(f"  - TF-IDF: max_features=10000, min_df=5, max_df=0.85")
    print(f"  - LDA: {num_topics} topics, alpha=0.01, beta=0.01, passes=50")
    print(f"  - BERT: all-MiniLM-L6-v2")
    
    # Run pipeline
    print("\n[3/6] Running BERT-LDA pipeline...")
    pipeline = BertLDAPipeline(preprocessor, tfidf, lda, bert, umap, clusterer)
    results = pipeline.run(docs)
    
    # Evaluate coherence
    print("\n[4/6] Evaluating topic coherence...")
    coherence = compute_coherence(
        results["topics"],
        results["clean_docs"],
        results["dictionary"]
    )
    
    # Display topics
    print("\n[5/6] Discovered topics:")
    for i, topic_words in enumerate(results["topics"]):
        print(f"Topic {i+1:2d}: {', '.join(topic_words[:10])}")
    
    # Compare with ground truth
    print("\n[6/6] Ground truth topics:")
    for i, topic in enumerate(sorted(set(true_topics))):
        count = true_topics.count(topic)
        print(f"  {topic:20s}: {count:4d} docs")
    
    # Results
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"Dataset: Reuters-21578 (Single-Label)")
    print(f"Documents: {len(docs)}")
    print(f"Topics: {num_topics}")
    print(f"Coherence Score (C_v): {coherence:.4f}")
    print(f"Vocabulary: {len(results['dictionary'])}")
    
    print("\n" + "="*70)
    print("COMPARISON")
    print("="*70)
    print("Previous (Multi-Label):")
    print("  - Coherence: 0.4760")
    print("  - Problem: Multi-label ambiguity")
    print("\nCurrent (Single-Label):")
    print(f"  - Coherence: {coherence:.4f}")
    print(f"  - Improvement: {coherence - 0.4760:+.4f}")
    
    if coherence > 0.55:
        print("\n✓ EXCELLENT! This is the expected range for single-label Reuters")
    elif coherence > 0.50:
        print("\n✓ GOOD! This is reasonable for Reuters")
    else:
        print("\n⚠️  Still low. Try:")
        print("  1. Increase LDA passes to 100")
        print("  2. Use top-10 topics only")
        print("  3. Check preprocessing")
    
    print("="*70)
