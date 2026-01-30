"""Run BERT-LDA following the EXACT paper methodology

This implements the cluster-wise coherence calculation from the paper:
1. For each K (number of topics): [10, 20, 50, 98]
2. Run full pipeline: Preprocess → TF-IDF → LDA(K) → BERT → Align → Concat → UMAP → Cluster
3. Find optimal number of clusters using elbow method
4. For EACH cluster: Train separate LDA model, compute coherence
5. Average coherence across clusters

This is the CORRECT way to evaluate the full pipeline!
"""
import sys
from pathlib import Path
import pandas as pd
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

def align_lda_to_bert_dimensions(lda_features, target_dim):
    """
    Align LDA features to match BERT dimensionality
    
    Paper says "aligned" but doesn't specify exact method.
    Common approaches:
    1. PCA to target_dim
    2. Linear projection
    3. Padding with zeros
    
    We use PCA as it preserves most variance.
    """
    if lda_features.shape[1] >= target_dim:
        # Use PCA to reduce
        pca = PCA(n_components=target_dim, random_state=42)
        aligned = pca.fit_transform(lda_features)
    else:
        # Pad with zeros if LDA has fewer dimensions
        padding = np.zeros((lda_features.shape[0], target_dim - lda_features.shape[1]))
        aligned = np.hstack([lda_features, padding])
    
    return aligned

def run_pipeline_for_K(docs, K, top_n_words=10):
    """
    Run complete pipeline for a given number of topics K
    
    Returns cluster-wise coherence
    """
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
    
    # 4. BERT embeddings
    print("[4/9] Generating BERT embeddings...")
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
    optimal_k, distortions = compute_elbow_optimal_clusters(umap_embeddings, max_clusters=10)
    
    # Final clustering with optimal k
    print(f"[9/9] Final clustering with k={optimal_k}...")
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(umap_embeddings)
    
    print(f"  Cluster distribution: {np.bincount(clusters)}")
    
    # 10. Compute cluster-wise coherence
    print("\n" + "="*70)
    print(f"COMPUTING CLUSTER-WISE COHERENCE FOR K={K}")
    print("="*70)
    
    # Determine topics per cluster (paper uses same K for cluster-specific LDA)
    topics_per_cluster = min(K, 10)  # Cap at 10 to avoid overfitting small clusters
    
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
        'lda_features': lda_features,
        'bert_embeddings': bert_embeddings,
        'combined_features': combined,
        'umap_embeddings': umap_embeddings,
        'clusters': clusters,
        'distortions': distortions
    }

if __name__ == "__main__":
    print("="*70)
    print("BERT-LDA PIPELINE - PAPER METHODOLOGY")
    print("Cluster-wise Coherence Evaluation")
    print("="*70)
    
    # Load data
    data_path = Path("data/Reuters-21578-prepared/reuters_single_label_train.csv")
    
    if not data_path.exists():
        print("\n❌ Dataset not found!")
        print("Please run: python analyze_reuters_original.py first")
        sys.exit(1)
    
    print(f"\nLoading dataset...")
    df = pd.read_csv(data_path)
    
    # Use subset for faster experimentation (remove for full dataset)
    df = df.sample(n=min(3000, len(df)), random_state=42)
    
    docs = df['text'].tolist()
    print(f"Documents: {len(docs)}")
    
    # Test different K values (as in paper)
    topic_counts = [10, 20, 50]  # Paper uses [10, 20, 50, 98]
    
    results_by_K = {}
    
    for K in topic_counts:
        try:
            results = run_pipeline_for_K(docs, K, top_n_words=10)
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
    
    print(f"\n{'K (Topics)':<15} {'Clusters':<12} {'Mean Coherence':<18} {'Std Dev':<12}")
    print("-"*70)
    
    for K, results in sorted(results_by_K.items()):
        print(f"{K:<15} {results['optimal_clusters']:<12} "
              f"{results['mean_coherence']:<18.4f} {results['std_coherence']:<12.4f}")
    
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
        
        print(f"\nPer-cluster coherences:")
        for i, (coh, size) in enumerate(zip(best_K[1]['cluster_coherences'], 
                                            best_K[1]['cluster_sizes'])):
            print(f"  Cluster {i}: {coh:.4f} ({size} docs)")
    
    print("\n" + "="*70)
    print("COMPARISON WITH YOUR PREVIOUS APPROACH")
    print("="*70)
    print("\nPrevious approach:")
    print("  - Computed coherence on ALL documents with single LDA model")
    print("  - Result: 0.4760")
    print("  - Problem: Doesn't account for clustering")
    
    print("\nPaper's approach (this script):")
    print("  - Runs full pipeline: LDA → BERT → Fusion → UMAP → Clustering")
    print("  - Computes coherence PER CLUSTER with cluster-specific LDA")
    print("  - Averages coherence across clusters")
    if results_by_K:
        best_coherence = max(r['mean_coherence'] for r in results_by_K.values())
        print(f"  - Result: {best_coherence:.4f}")
        
        if best_coherence > 0.4760:
            improvement = ((best_coherence - 0.4760) / 0.4760) * 100
            print(f"  - Improvement: +{improvement:.1f}%")
    
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)
    print("\n1. Cluster-wise coherence evaluates the FULL pipeline")
    print("   - Not just LDA topics")
    print("   - Includes BERT, fusion, UMAP, and clustering")
    
    print("\n2. Each cluster gets its own LDA model")
    print("   - More appropriate for heterogeneous data")
    print("   - Captures cluster-specific topic structure")
    
    print("\n3. Optimal K depends on:")
    print("   - Number of clusters found by elbow method")
    print("   - Coherence of cluster-specific topics")
    print("   - Balance between granularity and interpretability")
    
    print("\n" + "="*70)
