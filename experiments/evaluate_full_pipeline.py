"""Comprehensive evaluation of the FULL BERT-LDA pipeline

This evaluates ALL components:
1. LDA Topics → Coherence Score (what you're currently measuring)
2. BERT Embeddings → Semantic quality
3. Feature Fusion (LDA + BERT) → Combined representation quality
4. UMAP Reduction → Dimensionality reduction quality
5. K-Means Clustering → Final clustering quality

This shows what each component actually contributes!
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
from src.clustering.kmeans import KMeansClusterer
from src.evaluation.coherence import compute_coherence
from src.pipelines.bert_lda_pipeline import BertLDAPipeline

from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import cdist

def evaluate_lda_topics(topics, clean_docs, dictionary):
    """Evaluate LDA topic quality"""
    print("\n" + "="*70)
    print("1. LDA TOPIC QUALITY")
    print("="*70)
    
    # Coherence (what you're currently using)
    coherence = compute_coherence(topics, clean_docs, dictionary)
    print(f"Topic Coherence (C_v): {coherence:.4f}")
    print("  → Measures: How semantically related are words in each topic?")
    print("  → Higher is better (range: 0-1)")
    
    # Topic diversity
    all_words = set()
    for topic in topics:
        all_words.update(topic[:10])  # Top 10 words per topic
    
    total_words = sum(len(topic[:10]) for topic in topics)
    diversity = len(all_words) / total_words if total_words > 0 else 0
    print(f"\nTopic Diversity: {diversity:.4f}")
    print("  → Measures: How unique are topics from each other?")
    print("  → Higher is better (range: 0-1)")
    
    return {'coherence': coherence, 'diversity': diversity}

def evaluate_bert_embeddings(bert_embeddings, clean_docs):
    """Evaluate BERT embedding quality"""
    print("\n" + "="*70)
    print("2. BERT EMBEDDING QUALITY")
    print("="*70)
    
    # Embedding statistics
    print(f"Embedding dimensions: {bert_embeddings.shape[1]}")
    print(f"Number of documents: {bert_embeddings.shape[0]}")
    
    # Compute pairwise similarities
    similarities = cosine_similarity(bert_embeddings)
    np.fill_diagonal(similarities, 0)  # Exclude self-similarity
    
    avg_similarity = similarities.mean()
    std_similarity = similarities.std()
    
    print(f"\nAverage cosine similarity: {avg_similarity:.4f}")
    print("  → Measures: How similar are documents on average?")
    print("  → Too high (>0.8): Documents too similar, poor discrimination")
    print("  → Too low (<0.2): Documents too different, may lose structure")
    print("  → Optimal: 0.3-0.6")
    
    print(f"\nSimilarity std dev: {std_similarity:.4f}")
    print("  → Measures: Variance in document similarities")
    print("  → Higher is better (more diverse representations)")
    
    # Embedding norm statistics
    norms = np.linalg.norm(bert_embeddings, axis=1)
    print(f"\nEmbedding norm (mean): {norms.mean():.4f}")
    print(f"Embedding norm (std): {norms.std():.4f}")
    print("  → Measures: Magnitude consistency of embeddings")
    
    return {
        'avg_similarity': avg_similarity,
        'std_similarity': std_similarity,
        'avg_norm': norms.mean(),
        'std_norm': norms.std()
    }

def evaluate_feature_fusion(lda_features, bert_embeddings, fused_features):
    """Evaluate feature fusion quality"""
    print("\n" + "="*70)
    print("3. FEATURE FUSION QUALITY")
    print("="*70)
    
    print(f"LDA features shape: {lda_features.shape}")
    print(f"BERT features shape: {bert_embeddings.shape}")
    print(f"Fused features shape: {fused_features.shape}")
    
    # Check if fusion preserves information
    # Compute variance explained
    lda_var = np.var(lda_features, axis=0).sum()
    bert_var = np.var(bert_embeddings, axis=0).sum()
    fused_var = np.var(fused_features, axis=0).sum()
    
    print(f"\nTotal variance:")
    print(f"  LDA: {lda_var:.2f}")
    print(f"  BERT: {bert_var:.2f}")
    print(f"  Fused: {fused_var:.2f}")
    print(f"  → Fused should preserve variance from both")
    
    # Correlation between LDA and BERT features
    # Sample a few dimensions for correlation
    lda_sample = lda_features[:, :min(10, lda_features.shape[1])]
    bert_sample = bert_embeddings[:, :min(10, bert_embeddings.shape[1])]
    
    correlations = []
    for i in range(lda_sample.shape[1]):
        for j in range(bert_sample.shape[1]):
            corr = np.corrcoef(lda_sample[:, i], bert_sample[:, j])[0, 1]
            correlations.append(abs(corr))
    
    avg_corr = np.mean(correlations)
    print(f"\nAverage |correlation| between LDA and BERT: {avg_corr:.4f}")
    print("  → Measures: How complementary are LDA and BERT?")
    print("  → Lower is better (features capture different aspects)")
    print("  → <0.3: Complementary (good!)")
    print("  → >0.7: Redundant (fusion not helpful)")
    
    return {
        'lda_var': lda_var,
        'bert_var': bert_var,
        'fused_var': fused_var,
        'avg_correlation': avg_corr
    }

def evaluate_umap_reduction(fused_features, reduced_features):
    """Evaluate UMAP dimensionality reduction"""
    print("\n" + "="*70)
    print("4. UMAP DIMENSIONALITY REDUCTION")
    print("="*70)
    
    print(f"Input dimensions: {fused_features.shape[1]}")
    print(f"Output dimensions: {reduced_features.shape[1]}")
    print(f"Reduction ratio: {fused_features.shape[1] / reduced_features.shape[1]:.1f}x")
    
    # Compute pairwise distances before and after
    n_samples = min(1000, fused_features.shape[0])  # Sample for efficiency
    idx = np.random.choice(fused_features.shape[0], n_samples, replace=False)
    
    dist_before = cdist(fused_features[idx], fused_features[idx], metric='euclidean')
    dist_after = cdist(reduced_features[idx], reduced_features[idx], metric='euclidean')
    
    # Flatten and remove diagonal
    mask = ~np.eye(n_samples, dtype=bool)
    dist_before_flat = dist_before[mask]
    dist_after_flat = dist_after[mask]
    
    # Correlation of distances (structure preservation)
    dist_corr = np.corrcoef(dist_before_flat, dist_after_flat)[0, 1]
    
    print(f"\nDistance correlation: {dist_corr:.4f}")
    print("  → Measures: How well UMAP preserves pairwise distances")
    print("  → Higher is better (>0.7 is good)")
    print("  → UMAP focuses on local structure, so some distortion is expected")
    
    # Variance preserved
    var_before = np.var(fused_features, axis=0).sum()
    var_after = np.var(reduced_features, axis=0).sum()
    var_ratio = var_after / var_before
    
    print(f"\nVariance preserved: {var_ratio:.4f}")
    print("  → Measures: How much information is retained")
    print("  → Higher is better")
    
    return {
        'distance_correlation': dist_corr,
        'variance_ratio': var_ratio
    }

def evaluate_clustering(features, clusters, feature_name, true_labels=None):
    """Evaluate clustering quality"""
    print(f"\n{'='*70}")
    print(f"5. CLUSTERING QUALITY: {feature_name}")
    print(f"{'='*70}")
    
    # Internal metrics (don't need ground truth)
    silhouette = silhouette_score(features, clusters)
    db_score = davies_bouldin_score(features, clusters)
    ch_score = calinski_harabasz_score(features, clusters)
    
    print(f"Silhouette Score: {silhouette:.4f}")
    print("  → Measures: How well-separated and compact are clusters?")
    print("  → Range: -1 to 1, higher is better")
    print("  → >0.5: Strong structure")
    print("  → 0.25-0.5: Reasonable structure")
    print("  → <0.25: Weak structure")
    
    print(f"\nDavies-Bouldin Score: {db_score:.4f}")
    print("  → Measures: Average similarity between clusters")
    print("  → Lower is better (less overlap)")
    print("  → <1.0: Good separation")
    
    print(f"\nCalinski-Harabasz Score: {ch_score:.1f}")
    print("  → Measures: Ratio of between-cluster to within-cluster variance")
    print("  → Higher is better (more separated clusters)")
    
    results = {
        'silhouette': silhouette,
        'davies_bouldin': db_score,
        'calinski_harabasz': ch_score
    }
    
    # External metrics (if ground truth available)
    if true_labels is not None:
        ari = adjusted_rand_score(true_labels, clusters)
        nmi = normalized_mutual_info_score(true_labels, clusters)
        
        print(f"\n--- With Ground Truth ---")
        print(f"Adjusted Rand Index: {ari:.4f}")
        print("  → Measures: Agreement with true labels")
        print("  → Range: -1 to 1, higher is better")
        print("  → >0.5: Good agreement")
        
        print(f"\nNormalized Mutual Info: {nmi:.4f}")
        print("  → Measures: Shared information with true labels")
        print("  → Range: 0 to 1, higher is better")
        print("  → >0.5: Good agreement")
        
        results['ari'] = ari
        results['nmi'] = nmi
    
    return results

def compare_clustering_on_different_features(lda_features, bert_embeddings, fused_features, 
                                             reduced_features, num_clusters, true_labels=None):
    """Compare clustering quality on different feature spaces"""
    print("\n" + "="*70)
    print("CLUSTERING COMPARISON ACROSS FEATURE SPACES")
    print("="*70)
    print("\nThis shows which features produce better clusters!")
    
    from sklearn.cluster import KMeans
    
    results = {}
    
    # 1. LDA features only
    print("\n[1] Clustering on LDA features only...")
    kmeans_lda = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    clusters_lda = kmeans_lda.fit_predict(lda_features)
    results['lda'] = evaluate_clustering(lda_features, clusters_lda, "LDA Features", true_labels)
    
    # 2. BERT features only
    print("\n[2] Clustering on BERT features only...")
    kmeans_bert = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    clusters_bert = kmeans_bert.fit_predict(bert_embeddings)
    results['bert'] = evaluate_clustering(bert_embeddings, clusters_bert, "BERT Features", true_labels)
    
    # 3. Fused features
    print("\n[3] Clustering on Fused features (LDA + BERT)...")
    kmeans_fused = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    clusters_fused = kmeans_fused.fit_predict(fused_features)
    results['fused'] = evaluate_clustering(fused_features, clusters_fused, "Fused Features", true_labels)
    
    # 4. UMAP reduced features
    print("\n[4] Clustering on UMAP reduced features...")
    kmeans_umap = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    clusters_umap = kmeans_umap.fit_predict(reduced_features)
    results['umap'] = evaluate_clustering(reduced_features, clusters_umap, "UMAP Reduced", true_labels)
    
    return results

if __name__ == "__main__":
    print("="*70)
    print("COMPREHENSIVE BERT-LDA PIPELINE EVALUATION")
    print("="*70)
    print("\nThis evaluates ALL components, not just LDA coherence!")
    
    # Load data
    data_path = Path("data/Reuters-21578-prepared/reuters_single_label_train.csv")
    
    if not data_path.exists():
        print("\n❌ Dataset not found!")
        print("Please run: python analyze_reuters_original.py first")
        sys.exit(1)
    
    print(f"\nLoading dataset...")
    df = pd.read_csv(data_path)
    
    # Use subset for faster evaluation
    df = df.sample(n=min(2000, len(df)), random_state=42)
    
    docs = df['text'].tolist()
    true_topics = df['topic'].tolist()
    
    # Convert topics to numeric labels
    unique_topics = sorted(set(true_topics))
    topic_to_id = {topic: i for i, topic in enumerate(unique_topics)}
    true_labels = [topic_to_id[topic] for topic in true_topics]
    
    print(f"Documents: {len(docs)}")
    print(f"Unique topics: {len(unique_topics)}")
    
    # Run pipeline
    print("\nRunning BERT-LDA pipeline...")
    preprocessor = TextPreprocessor()
    tfidf = TFIDFExtractor(max_features=10000, min_df=5, max_df=0.85)
    lda = LDAModel(num_topics=len(unique_topics), alpha=0.01, beta=0.01, passes=50)
    bert = BERTEmbedder("sentence-transformers/all-MiniLM-L6-v2", normalize=True)
    umap = UMAPReducer(n_neighbors=15, n_components=2, min_dist=0.1)
    clusterer = KMeansClusterer(k=len(unique_topics))
    
    pipeline = BertLDAPipeline(preprocessor, tfidf, lda, bert, umap, clusterer)
    results = pipeline.run(docs)
    
    # Evaluate each component
    print("\n" + "="*70)
    print("COMPONENT-BY-COMPONENT EVALUATION")
    print("="*70)
    
    # 1. LDA Topics
    lda_metrics = evaluate_lda_topics(
        results['topics'],
        results['clean_docs'],
        results['dictionary']
    )
    
    # 2. BERT Embeddings
    bert_metrics = evaluate_bert_embeddings(
        results['bert_embeddings'],
        results['clean_docs']
    )
    
    # 3. Feature Fusion
    fusion_metrics = evaluate_feature_fusion(
        results['lda_features'],
        results['bert_embeddings'],
        results['fused_features']
    )
    
    # 4. UMAP Reduction
    umap_metrics = evaluate_umap_reduction(
        results['fused_features'],
        results['reduced_embeddings']
    )
    
    # 5. Clustering Comparison
    clustering_results = compare_clustering_on_different_features(
        results['lda_features'],
        results['bert_embeddings'],
        results['fused_features'],
        results['reduced_embeddings'],
        len(unique_topics),
        true_labels
    )
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY: WHAT EACH COMPONENT CONTRIBUTES")
    print("="*70)
    
    print(f"\n1. LDA Topics:")
    print(f"   Coherence: {lda_metrics['coherence']:.4f}")
    print(f"   Diversity: {lda_metrics['diversity']:.4f}")
    print(f"   → LDA discovers interpretable topics")
    
    print(f"\n2. BERT Embeddings:")
    print(f"   Avg Similarity: {bert_metrics['avg_similarity']:.4f}")
    print(f"   → BERT captures semantic relationships")
    
    print(f"\n3. Feature Fusion:")
    print(f"   LDA-BERT Correlation: {fusion_metrics['avg_correlation']:.4f}")
    if fusion_metrics['avg_correlation'] < 0.3:
        print(f"   → ✓ Features are complementary (good!)")
    else:
        print(f"   → ⚠️  Features may be redundant")
    
    print(f"\n4. UMAP Reduction:")
    print(f"   Distance Correlation: {umap_metrics['distance_correlation']:.4f}")
    print(f"   → UMAP preserves local structure")
    
    print(f"\n5. Clustering Quality:")
    print(f"   {'Feature Space':<20} {'Silhouette':>12} {'ARI':>8} {'NMI':>8}")
    print(f"   {'-'*50}")
    for name, metrics in clustering_results.items():
        ari_str = f"{metrics.get('ari', 0):.4f}" if 'ari' in metrics else "N/A"
        nmi_str = f"{metrics.get('nmi', 0):.4f}" if 'nmi' in metrics else "N/A"
        print(f"   {name.upper():<20} {metrics['silhouette']:>12.4f} {ari_str:>8} {nmi_str:>8}")
    
    # Determine best feature space
    best_feature = max(clustering_results.items(), key=lambda x: x[1]['silhouette'])
    
    print(f"\n{'='*70}")
    print(f"CONCLUSION")
    print(f"{'='*70}")
    print(f"\nBest feature space for clustering: {best_feature[0].upper()}")
    print(f"Silhouette score: {best_feature[1]['silhouette']:.4f}")
    
    if best_feature[0] == 'fused':
        print("\n✓ Fusion is working! LDA + BERT together are better than either alone.")
    elif best_feature[0] == 'bert':
        print("\n⚠️  BERT alone is better. LDA may not be adding value.")
    elif best_feature[0] == 'lda':
        print("\n⚠️  LDA alone is better. BERT may not be adding value.")
    else:
        print("\n✓ UMAP reduction is effective for clustering.")
    
    print("\n" + "="*70)
    print("KEY INSIGHT")
    print("="*70)
    print("Coherence only measures LDA topic quality (component #1).")
    print("To evaluate the FULL pipeline, you need to measure:")
    print("  - BERT embedding quality (component #2)")
    print("  - Feature fusion effectiveness (component #3)")
    print("  - UMAP reduction quality (component #4)")
    print("  - Final clustering performance (component #5)")
    print("\nThis script shows you ALL of these!")
    print("="*70)
