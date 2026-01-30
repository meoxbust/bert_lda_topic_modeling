"""Test different BERT models to see impact on coherence

This script compares:
1. Current: all-MiniLM-L6-v2 (384 dims, fast, general purpose)
2. Better: all-mpnet-base-v2 (768 dims, slower, better quality)
3. Domain-specific: Consider financial/news domain models
"""
import sys
from pathlib import Path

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
import time

def test_bert_model(docs, model_name, model_description, use_subset=True):
    """Test a specific BERT model"""
    print(f"\n{'='*70}")
    print(f"Testing: {model_description}")
    print(f"Model: {model_name}")
    print(f"{'='*70}")
    
    # Use subset for faster testing
    test_docs = docs[:2000] if use_subset else docs
    print(f"Documents: {len(test_docs)}")
    
    # Initialize components
    preprocessor = TextPreprocessor()
    tfidf = TFIDFExtractor(max_features=10000, min_df=5, max_df=0.85)
    lda = LDAModel(num_topics=50, alpha=0.01, beta=0.01, passes=50)
    
    # Test this BERT model
    print(f"Loading BERT model: {model_name}...")
    start_time = time.time()
    bert = BERTEmbedder(model_name, normalize=True)
    load_time = time.time() - start_time
    print(f"Model loaded in {load_time:.2f}s")
    
    umap = UMAPReducer(n_neighbors=15, n_components=2, min_dist=0.1)
    clusterer = KMeansClusterer(k=50)
    
    # Run pipeline
    pipeline = BertLDAPipeline(preprocessor, tfidf, lda, bert, umap, clusterer)
    
    print("Running pipeline...")
    start_time = time.time()
    results = pipeline.run(test_docs)
    pipeline_time = time.time() - start_time
    
    # Evaluate
    print("Computing coherence...")
    coherence = compute_coherence(
        results["topics"],
        results["clean_docs"],
        results["dictionary"]
    )
    
    print(f"\n✓ Coherence Score: {coherence:.4f}")
    print(f"✓ BERT embedding dims: {results['bert_embeddings'].shape[1]}")
    print(f"✓ Pipeline time: {pipeline_time:.1f}s")
    print(f"✓ Vocabulary: {len(results['dictionary'])}")
    
    return {
        'coherence': coherence,
        'embedding_dims': results['bert_embeddings'].shape[1],
        'time': pipeline_time,
        'vocab_size': len(results['dictionary'])
    }

if __name__ == "__main__":
    print("="*70)
    print("BERT MODEL COMPARISON FOR REUTERS-21578")
    print("="*70)
    
    # Load data
    print("\nLoading Reuters-21578 dataset...")
    loader = ReutersLoader(data_dir="data/Reuters-21578", split_type="ModApte")
    docs, topics, df = loader.load_data(subset="train", min_doc_length=50)
    print(f"Total documents: {len(docs)}")
    
    results = {}
    
    # Model 1: Current (MiniLM - small, fast)
    try:
        results['MiniLM-L6 (Current)'] = test_bert_model(
            docs,
            "sentence-transformers/all-MiniLM-L6-v2",
            "MiniLM-L6 (Current) - 384 dims, fast, general",
            use_subset=True
        )
    except Exception as e:
        print(f"Error with MiniLM-L6: {e}")
    
    # Model 2: MPNet (better quality)
    try:
        results['MPNet-base (Better)'] = test_bert_model(
            docs,
            "sentence-transformers/all-mpnet-base-v2",
            "MPNet-base (Better) - 768 dims, slower, higher quality",
            use_subset=True
        )
    except Exception as e:
        print(f"Error with MPNet: {e}")
    
    # Model 3: MiniLM-L12 (middle ground)
    try:
        results['MiniLM-L12 (Middle)'] = test_bert_model(
            docs,
            "sentence-transformers/all-MiniLM-L12-v2",
            "MiniLM-L12 (Middle) - 384 dims, medium speed",
            use_subset=True
        )
    except Exception as e:
        print(f"Error with MiniLM-L12: {e}")
    
    # Model 4: DistilBERT (alternative)
    try:
        results['DistilBERT (Alternative)'] = test_bert_model(
            docs,
            "sentence-transformers/distilbert-base-nli-mean-tokens",
            "DistilBERT - 768 dims, good balance",
            use_subset=True
        )
    except Exception as e:
        print(f"Error with DistilBERT: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(f"{'Model':<30} {'Coherence':>12} {'Dims':>8} {'Time':>10}")
    print("-"*70)
    
    for model_name, result in results.items():
        print(f"{model_name:<30} {result['coherence']:>12.4f} {result['embedding_dims']:>8} {result['time']:>9.1f}s")
    
    # Analysis
    print("\n" + "="*70)
    print("ANALYSIS")
    print("="*70)
    
    if len(results) > 1:
        best_model = max(results.items(), key=lambda x: x[1]['coherence'])
        worst_model = min(results.items(), key=lambda x: x[1]['coherence'])
        
        improvement = best_model[1]['coherence'] - worst_model[1]['coherence']
        improvement_pct = (improvement / worst_model[1]['coherence']) * 100
        
        print(f"Best model: {best_model[0]}")
        print(f"  Coherence: {best_model[1]['coherence']:.4f}")
        print(f"\nWorst model: {worst_model[0]}")
        print(f"  Coherence: {worst_model[1]['coherence']:.4f}")
        print(f"\nImprovement: {improvement:.4f} ({improvement_pct:.1f}%)")
        
        if improvement < 0.02:
            print("\n⚠️  BERT model has MINIMAL impact (<0.02 improvement)")
            print("    The issue is likely NOT the BERT model!")
            print("    Check:")
            print("    1. LDA quality (are topics coherent?)")
            print("    2. Preprocessing (too aggressive?)")
            print("    3. Dataset quality (are docs too short?)")
            print("    4. Evaluation metric (is C_v appropriate?)")
        else:
            print(f"\n✓ BERT model makes a difference (+{improvement:.4f})")
            print(f"  Recommendation: Use {best_model[0]}")
    
    print("\n" + "="*70)
    print("IMPORTANT NOTE")
    print("="*70)
    print("BERT model typically has SMALL impact on coherence (±0.02-0.05)")
    print("because coherence measures LDA topic quality, not BERT quality.")
    print("\nBERT mainly affects:")
    print("  - Clustering quality (not measured by coherence)")
    print("  - Document similarity (not measured by coherence)")
    print("  - Downstream tasks (classification, retrieval)")
    print("\nIf coherence is still low, the problem is likely:")
    print("  1. LDA hyperparameters (alpha, beta, passes)")
    print("  2. Number of topics (too few or too many)")
    print("  3. Preprocessing quality")
    print("  4. Dataset characteristics")
    print("="*70)
