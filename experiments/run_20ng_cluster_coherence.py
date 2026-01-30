"""Run BERT-LDA on 20 Newsgroups with Cluster-Wise Coherence

This implements the paper's methodology on 20 Newsgroups dataset:
1. For each K (number of topics): [10, 20, 50]
2. Run full pipeline: LDA → BERT → Align → Concat → UMAP → Cluster
3. Find optimal clusters using elbow method
4. Compute coherence per cluster, then average

20 Newsgroups is ideal because:
- 20 ground-truth categories (perfect for validation)
- Longer documents than Reuters (better for topic modeling)
- Well-balanced classes
"""
import sys
from pathlib import Path
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing.preprocessor import TextPreprocessor
from src.feature_extraction.tfidf import TFIDFExtractor
from src.feature_extraction.lda import LDAModel
from src.feature_extraction.bert_embeddings import BERTEmbedder
from src.dimensionality_reduction.umap_reducer import UMAPReducer
from src.evaluation.cluster_coherence import compute_cluster_wise_coherence, compute_elbow_optimal_clusters
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

def align_lda_to_bert_dimensions(lda_features, target_dim):
    """Align LDA features to match BERT dimensionality using PCA"""
    if lda_features.shape[1] >= target_dim:
        pca = PCA(n_components=target_dim, random_state=42)
        aligned = pca.fit_transform(lda_features)
    else:
        padding = np.zeros((lda_features.shape[0], target_dim - lda_features.shape[1]))
        aligned = np.hstack([lda_features, padding])
    return aligned

def run_pipeline_for_K(docs, K, true_labels=None, top_n_words=10):
    """Run complete pipeline for a given number of topics K"""
    print("\n" + "="*70)
    print(f"RUNNING PIPELINE FOR K={K} TOPICS")
    print("="*70)
    
    # 1. Preprocessing
    print("\n[1/9] Preprocessing...")
    preprocessor = TextPreprocessor()
    docs_clean = preprocessor.preprocess(docs)
    tokenized_docs = [doc.split() for doc in docs_clean]
    
    # 2. TF-IDF
    print("[2/9] TF-IDF extraction...")
    tfidf = TFIDFExtractor(max_features=10000, min_df=5, max_df=0.85)
    tfidf_corpus, bow_corpus, dictionary, filtered_docs = tfidf.fit_transform(tokenized_docs)
    print(f"  Vocabulary size: {len(dictionary)}")
    
    # 3. LDA with K topics
    print(f"[3/9] Training LDA with {K} topics...")
    lda = LDAModel(num_topics=K, alpha=0.01, beta=0.01, passes=50)
    lda.fit(tfidf_corpus, dictionary)
    lda_features = lda.document_topic_matrix(bow_corpus)
    print(f"  LDA features shape: {lda_features.shape}")
    
    # Show sample topics
    topics = lda.get_topics()
    print(f"\n  Sample LDA topics (first 3):")
    for i, topic_words in enumerate(topics[:3]):
        print(f"    Topic {i+1}: {', '.join(topic_words[:8])}")
    
    # 4. BERT embeddings
    print("\n[4/9] Generating BERT embeddings...")
    bert = BERTEmbedder("sentence-transformers/all-MiniLM-L6-v2", normalize=True)
    bert_embeddings = bert.encode(filtered_docs)
    print(f"  BERT embeddings shape: {bert_embeddings.shape}")
    
    # 5. Align LDA to BERT dimensions
    print("[5/9] Aligning LDA to BERT dimensions...")
    lda_aligned = align_lda_to_bert_dimensions(lda_features, bert_embeddings.shape[1])
    print(f"  Aligned LDA shape: {lda_aligned.shape}")
    
    # 6. Concatenate (fusion)
    print("[6/9] Fusing features...")
    combined = np.hstack([bert_embeddings, lda_aligned])
    print(f"  Combined features shape: {combined.shape}")
    
    # 7. UMAP dimensionality reduction
    print("[7/9] UMAP dimensionality reduction...")
    umap = UMAPReducer(n_neighbors=15, n_components=2, min_dist=0.1)
    umap_embeddings = umap.fit_transform(combined)
    print(f"  UMAP embeddings shape: {umap_embeddings.shape}")
    
    # 8. Find optimal clusters using elbow method
    print("[8/9] Finding optimal number of clusters...")
    optimal_k, distortions = compute_elbow_optimal_clusters(umap_embeddings, max_clusters=25)
    
    # Final clustering with optimal k
    print(f"[9/9] Final clustering with k={optimal_k}...")
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(umap_embeddings)
    print(f"  Cluster distribution: {np.bincount(clusters)}")
    
    # Compare with ground truth if available
    if true_labels is not None:
        ari = adjusted_rand_score(true_labels, clusters)
        nmi = normalized_mutual_info_score(true_labels, clusters)
        print(f"\n  Clustering vs Ground Truth:")
        print(f"    Adjusted Rand Index: {ari:.4f}")
        print(f"    Normalized Mutual Info: {nmi:.4f}")
    
    # 10. Compute cluster-wise coherence
    print("\n" + "="*70)
    print(f"COMPUTING CLUSTER-WISE COHERENCE FOR K={K}")
    print("="*70)
    
    topics_per_cluster = min(K, 10)
    
    coherence_results = compute_cluster_wise_coherence(
        clusters=clusters,
        tokenized_docs=tokenized_docs,
        tfidf_corpus=tfidf_corpus,
        dictionary=dictionary,
        num_topics_per_cluster=topics_per_cluster,
        alpha=0.01,
        beta=0.01,
        top_n_words=top_n_words,
        coherence_type='c_v'
    )
    
    return {
        'K': K,
        'optimal_clusters': optimal_k,
        'mean_coherence': coherence_results['mean_coherence'],
        'cluster_coherences': coherence_results['cluster_coherences'],
        'cluster_sizes': coherence_results['cluster_sizes'],
        'std_coherence': coherence_results.get('std_coherence', 0),
        'ari': ari if true_labels is not None else None,
        'nmi': nmi if true_labels is not None else None,
        'clusters': clusters,
        'distortions': distortions
    }

if __name__ == "__main__":
    print("="*70)
    print("20 NEWSGROUPS - CLUSTER-WISE COHERENCE EVALUATION")
    print("="*70)
    
    # Load 20 Newsgroups dataset
    print("\nLoading 20 Newsgroups dataset...")
    
    try:
        # Try HuggingFace datasets first (more reliable)
        from datasets import load_dataset
        print("  Using HuggingFace datasets...")
        dataset = load_dataset("SetFit/20_newsgroups", split="train")
        docs = dataset["text"]
        labels = dataset["label"]
        
        # Get unique labels and create label names
        unique_labels = sorted(set(labels))
        # The SetFit dataset uses numeric labels, create generic names
        label_names = [f"category_{i}" for i in unique_labels]
        
        # Try to get actual category names if available
        if hasattr(dataset.features["label"], "names"):
            label_names = dataset.features["label"].names
        elif "label_text" in dataset.column_names:
            # Some datasets have text labels
            label_texts = dataset["label_text"]
            label_names = sorted(set(label_texts))
        
        print(f"  Loaded {len(docs)} documents")
        print(f"  Categories: {len(label_names)}")
    except (ImportError, Exception) as e:
        print(f"  HuggingFace failed: {e}")
        # Fallback to sklearn
        print("  Using sklearn datasets...")
        from sklearn.datasets import fetch_20newsgroups
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context
        
        newsgroups = fetch_20newsgroups(
            subset="train",
            remove=("headers", "footers", "quotes"),
            shuffle=True,
            random_state=42
        )
        docs = newsgroups.data
        labels = newsgroups.target
        label_names = newsgroups.target_names
        print(f"  Loaded {len(docs)} documents")
        print(f"  Categories: {len(label_names)}")
    
    # Show category distribution
    print(f"\n  Category distribution:")
    unique, counts = np.unique(labels, return_counts=True)
    for i, (cat_id, count) in enumerate(zip(unique[:5], counts[:5])):
        print(f"    {label_names[cat_id]}: {count} docs")
    print(f"    ... ({len(unique)} categories total)")
    
    # Use subset for faster experimentation (remove for full dataset)
    if len(docs) > 5000:
        print(f"\n  Using subset of 5000 documents for faster experimentation...")
        indices = np.random.choice(len(docs), 5000, replace=False)
        # Convert to Python int to avoid numpy int64 indexing issues
        indices = [int(i) for i in indices]
        docs = [docs[i] for i in indices]
        labels = [labels[i] for i in indices]
    
    print(f"\n  Final dataset: {len(docs)} documents")
    
    # Test different K values
    topic_counts = [10, 20, 50]  # Paper uses [10, 20, 50, 98]
    
    results_by_K = {}
    
    for K in topic_counts:
        try:
            results = run_pipeline_for_K(docs, K, true_labels=labels, top_n_words=10)
            results_by_K[K] = results
        except Exception as e:
            print(f"\n❌ Error for K={K}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Summary
    print("\n" + "="*70)
    print("FINAL RESULTS - CLUSTER-WISE COHERENCE")
    print("="*70)
    
    print(f"\n{'K':<8} {'Clusters':<10} {'Coherence':<12} {'Std Dev':<10} {'ARI':<8} {'NMI':<8}")
    print("-"*70)
    
    for K, results in sorted(results_by_K.items()):
        ari_str = f"{results['ari']:.4f}" if results['ari'] is not None else "N/A"
        nmi_str = f"{results['nmi']:.4f}" if results['nmi'] is not None else "N/A"
        print(f"{K:<8} {results['optimal_clusters']:<10} "
              f"{results['mean_coherence']:<12.4f} {results['std_coherence']:<10.4f} "
              f"{ari_str:<8} {nmi_str:<8}")
    
    # Find best K
    if results_by_K:
        best_K = max(results_by_K.items(), key=lambda x: x[1]['mean_coherence'])
        
        print("\n" + "="*70)
        print("BEST CONFIGURATION")
        print("="*70)
        print(f"Best K: {best_K[0]}")
        print(f"Optimal clusters: {best_K[1]['optimal_clusters']}")
        print(f"Mean coherence: {best_K[1]['mean_coherence']:.4f}")
        print(f"Std dev: {best_K[1]['std_coherence']:.4f}")
        
        if best_K[1]['ari'] is not None:
            print(f"Adjusted Rand Index: {best_K[1]['ari']:.4f}")
            print(f"Normalized Mutual Info: {best_K[1]['nmi']:.4f}")
        
        print(f"\nPer-cluster coherences:")
        for i, (coh, size) in enumerate(zip(best_K[1]['cluster_coherences'][:10], 
                                            best_K[1]['cluster_sizes'][:10])):
            print(f"  Cluster {i}: {coh:.4f} ({size} docs)")
        if len(best_K[1]['cluster_coherences']) > 10:
            print(f"  ... ({len(best_K[1]['cluster_coherences'])} clusters total)")
    
    print("\n" + "="*70)
    print("COMPARISON WITH REUTERS")
    print("="*70)
    
    if results_by_K:
        best_20ng = max(r['mean_coherence'] for r in results_by_K.values())
        print(f"\n20 Newsgroups (this run):")
        print(f"  Best coherence: {best_20ng:.4f}")
        print(f"  Ground truth categories: 20")
        print(f"  Document length: Longer (avg ~500 words)")
        
        print(f"\nReuters-21578 (expected):")
        print(f"  Best coherence: ~0.55-0.60")
        print(f"  Ground truth topics: 23-50")
        print(f"  Document length: Shorter (avg ~90 words)")
        
        if best_20ng > 0.55:
            print(f"\n✓ 20 Newsgroups achieves higher coherence!")
            print(f"  Reason: Longer documents, clearer topic boundaries")
        else:
            print(f"\n⚠️  Coherence lower than expected")
            print(f"  Try: Increase K, adjust preprocessing, or use more documents")
    
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)
    
    print("\n1. 20 Newsgroups vs Reuters:")
    print("   - 20NG has longer documents → Better for topic modeling")
    print("   - 20NG has clearer categories → Higher coherence expected")
    print("   - Reuters is multi-label → More challenging")
    
    print("\n2. Cluster-wise coherence shows:")
    print("   - How well the full pipeline works")
    print("   - Whether BERT+LDA fusion is effective")
    print("   - If clustering captures meaningful structure")
    
    print("\n3. Ground truth comparison (ARI/NMI):")
    print("   - Shows if discovered clusters match true categories")
    print("   - High ARI/NMI → Good clustering")
    print("   - Low ARI/NMI → Clusters don't match categories")
    
    print("\n4. Optimal K selection:")
    print("   - Balance between granularity and interpretability")
    print("   - Higher K → More specific topics, but may overfit")
    print("   - Lower K → More general topics, but may underfit")
    
    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)
    
    if results_by_K:
        best_coherence = max(r['mean_coherence'] for r in results_by_K.values())
        
        if best_coherence > 0.60:
            print("\n✓ Excellent results! The pipeline is working well.")
            print("  - Coherence > 0.60 indicates strong topic quality")
            print("  - Consider testing on downstream tasks")
        elif best_coherence > 0.50:
            print("\n✓ Good results! The pipeline is performing reasonably.")
            print("  - Try increasing K to 98 for more granular topics")
            print("  - Experiment with different BERT models")
        else:
            print("\n⚠️  Results could be improved:")
            print("  - Try more LDA iterations (passes=100)")
            print("  - Adjust preprocessing (less aggressive)")
            print("  - Use larger vocabulary (max_features=15000)")
            print("  - Try different BERT models (MPNet, RoBERTa)")
    
    print("\n" + "="*70)
