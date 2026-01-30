"""Diagnose why coherence is still low after improvements

This script helps identify the REAL cause of low coherence by:
1. Testing LDA-only (without BERT) to isolate the issue
2. Analyzing topic quality
3. Checking preprocessing impact
4. Comparing with baseline methods
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.reuters_loader import ReutersLoader
from src.preprocessing.preprocessor import TextPreprocessor
from src.feature_extraction.tfidf import TFIDFExtractor
from src.feature_extraction.lda import LDAModel
from src.evaluation.coherence import compute_coherence
import numpy as np

def test_lda_only(docs, config_name, num_topics, tfidf_params, lda_params, preprocessing_level="standard"):
    """Test LDA without BERT to isolate coherence issues"""
    print(f"\n{'='*70}")
    print(f"Testing: {config_name}")
    print(f"{'='*70}")
    
    # Preprocessing
    if preprocessing_level == "minimal":
        print("Preprocessing: MINIMAL (keep more words)")
        preprocessor = TextPreprocessor()
        # Override to be less aggressive
        clean_docs = [doc.lower() for doc in docs]
    elif preprocessing_level == "none":
        print("Preprocessing: NONE (raw text)")
        clean_docs = docs
    else:
        print("Preprocessing: STANDARD")
        preprocessor = TextPreprocessor()
        clean_docs = preprocessor.preprocess(docs)
    
    tokenized = [doc.split() for doc in clean_docs]
    
    # TF-IDF
    print(f"TF-IDF params: {tfidf_params}")
    tfidf = TFIDFExtractor(**tfidf_params)
    tfidf_corpus, bow_corpus, dictionary, filtered_docs = tfidf.fit_transform(tokenized)
    
    print(f"Vocabulary size: {len(dictionary)}")
    print(f"Avg words per doc (after filtering): {np.mean([len(doc.split()) for doc in filtered_docs]):.1f}")
    
    # Check if docs are too short
    short_docs = sum(1 for doc in filtered_docs if len(doc.split()) < 10)
    print(f"Documents with <10 words: {short_docs}/{len(filtered_docs)} ({100*short_docs/len(filtered_docs):.1f}%)")
    
    # LDA
    print(f"LDA params: {lda_params}")
    lda = LDAModel(**lda_params)
    lda.fit(tfidf_corpus, dictionary)
    topics = lda.get_topics()
    
    # Show sample topics
    print(f"\nSample topics (first 3):")
    for i, topic_words in enumerate(topics[:3]):
        print(f"  Topic {i+1}: {', '.join(topic_words[:8])}")
    
    # Coherence
    coherence = compute_coherence(topics, clean_docs, dictionary)
    
    print(f"\n✓ Coherence Score: {coherence:.4f}")
    print(f"✓ Topics: {len(topics)}")
    print(f"✓ Vocabulary: {len(dictionary)}")
    
    return coherence, topics, dictionary

if __name__ == "__main__":
    print("="*70)
    print("DIAGNOSING LOW COHERENCE ON REUTERS-21578")
    print("="*70)
    
    # Load data
    print("\nLoading Reuters-21578 dataset...")
    loader = ReutersLoader(data_dir="data/Reuters-21578", split_type="ModApte")
    docs, topics_labels, df = loader.load_data(subset="train", min_doc_length=50)
    
    # Use subset for faster testing
    test_docs = docs[:3000]
    print(f"Using {len(test_docs)} documents for diagnosis")
    
    results = {}
    
    # Test 1: Current configuration
    print("\n" + "="*70)
    print("TEST 1: Current Configuration")
    print("="*70)
    results['Current'] = test_lda_only(
        test_docs,
        "Current Configuration",
        num_topics=50,
        tfidf_params={'max_features': 10000, 'min_df': 5, 'max_df': 0.85},
        lda_params={'num_topics': 50, 'alpha': 0.01, 'beta': 0.01, 'passes': 50},
        preprocessing_level="standard"
    )
    
    # Test 2: More LDA iterations
    print("\n" + "="*70)
    print("TEST 2: More LDA Iterations (passes=100)")
    print("="*70)
    results['More Iterations'] = test_lda_only(
        test_docs,
        "More LDA Iterations",
        num_topics=50,
        tfidf_params={'max_features': 10000, 'min_df': 5, 'max_df': 0.85},
        lda_params={'num_topics': 50, 'alpha': 0.01, 'beta': 0.01, 'passes': 100},
        preprocessing_level="standard"
    )
    
    # Test 3: Different alpha/beta
    print("\n" + "="*70)
    print("TEST 3: Symmetric Dirichlet (alpha=beta=1/K)")
    print("="*70)
    results['Symmetric Prior'] = test_lda_only(
        test_docs,
        "Symmetric Dirichlet Prior",
        num_topics=50,
        tfidf_params={'max_features': 10000, 'min_df': 5, 'max_df': 0.85},
        lda_params={'num_topics': 50, 'alpha': 1/50, 'beta': 1/50, 'passes': 50},
        preprocessing_level="standard"
    )
    
    # Test 4: Fewer topics
    print("\n" + "="*70)
    print("TEST 4: Fewer Topics (30 instead of 50)")
    print("="*70)
    results['Fewer Topics'] = test_lda_only(
        test_docs,
        "Fewer Topics",
        num_topics=30,
        tfidf_params={'max_features': 10000, 'min_df': 5, 'max_df': 0.85},
        lda_params={'num_topics': 30, 'alpha': 0.01, 'beta': 0.01, 'passes': 50},
        preprocessing_level="standard"
    )
    
    # Test 5: Less aggressive preprocessing
    print("\n" + "="*70)
    print("TEST 5: Minimal Preprocessing")
    print("="*70)
    results['Minimal Preprocessing'] = test_lda_only(
        test_docs,
        "Minimal Preprocessing",
        num_topics=50,
        tfidf_params={'max_features': 10000, 'min_df': 5, 'max_df': 0.85},
        lda_params={'num_topics': 50, 'alpha': 0.01, 'beta': 0.01, 'passes': 50},
        preprocessing_level="minimal"
    )
    
    # Test 6: Larger vocabulary
    print("\n" + "="*70)
    print("TEST 6: Larger Vocabulary (15000 features)")
    print("="*70)
    results['Larger Vocab'] = test_lda_only(
        test_docs,
        "Larger Vocabulary",
        num_topics=50,
        tfidf_params={'max_features': 15000, 'min_df': 3, 'max_df': 0.9},
        lda_params={'num_topics': 50, 'alpha': 0.01, 'beta': 0.01, 'passes': 50},
        preprocessing_level="standard"
    )
    
    # Summary
    print("\n" + "="*70)
    print("DIAGNOSIS RESULTS")
    print("="*70)
    print(f"{'Configuration':<30} {'Coherence':>12} {'Change':>12}")
    print("-"*70)
    
    baseline = results['Current'][0]
    for config_name, (coherence, topics, dictionary) in results.items():
        change = coherence - baseline
        change_str = f"+{change:.4f}" if change > 0 else f"{change:.4f}"
        print(f"{config_name:<30} {coherence:>12.4f} {change_str:>12}")
    
    # Find best
    best_config = max(results.items(), key=lambda x: x[1][0])
    
    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)
    
    print(f"\nBest configuration: {best_config[0]}")
    print(f"Coherence: {best_config[1][0]:.4f}")
    
    improvement = best_config[1][0] - baseline
    
    if improvement < 0.03:
        print("\n⚠️  WARNING: Minimal improvement across all tests!")
        print("\nPossible root causes:")
        print("1. Dataset quality: Reuters docs are SHORT (avg 90 words)")
        print("   → Short docs = less context = lower coherence")
        print("2. Multi-label nature: Reuters has overlapping topics")
        print("   → Hard to discover clean topic boundaries")
        print("3. Evaluation metric: C_v coherence may not be ideal for Reuters")
        print("   → Try other metrics: U_mass, NPMI")
        print("4. Ground truth mismatch: LDA discovers latent topics")
        print("   → May not align with Reuters' labeled categories")
        
        print("\n💡 What to try next:")
        print("1. Use LONGER documents (increase min_doc_length to 200)")
        print("2. Try hierarchical LDA or other topic models")
        print("3. Evaluate using different metrics (not just C_v)")
        print("4. Compare with baseline (standard LDA on 20newsgroups)")
        print("5. Check if paper used different Reuters preprocessing")
    else:
        print(f"\n✓ Found improvement: +{improvement:.4f}")
        print(f"\nRecommendation: Use '{best_config[0]}' configuration")
    
    print("\n" + "="*70)
    print("IMPORTANT: BERT MODEL WON'T HELP MUCH")
    print("="*70)
    print("Coherence measures LDA topic quality, NOT BERT quality.")
    print("Changing BERT model typically improves coherence by <0.02")
    print("\nBERT affects:")
    print("  ✓ Clustering quality (use silhouette score)")
    print("  ✓ Document retrieval (use precision/recall)")
    print("  ✓ Classification (use accuracy/F1)")
    print("\nBERT does NOT directly affect:")
    print("  ✗ Topic coherence (that's LDA's job)")
    print("="*70)
