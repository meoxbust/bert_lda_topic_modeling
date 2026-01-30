"""Cluster-wise coherence evaluation for BERT-LDA pipeline

This implements the coherence calculation from the paper:
1. Run full pipeline (BERT + LDA + Fusion + UMAP + Clustering)
2. For each cluster, train a separate LDA model on cluster documents
3. Compute coherence for each cluster's LDA model
4. Average coherence across all clusters

This is DIFFERENT from just computing LDA coherence on all documents!
"""
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora import Dictionary
import numpy as np

def compute_cluster_wise_coherence(clusters, tokenized_docs, tfidf_corpus, dictionary, 
                                   num_topics_per_cluster, alpha=0.01, beta=0.01, 
                                   top_n_words=10, coherence_type='c_v',
                                   min_docs_per_cluster=50):
    """
    Compute coherence per cluster, then average
    
    Args:
        clusters: Array of cluster assignments (length N_docs)
        tokenized_docs: List of tokenized documents (for coherence calculation)
        tfidf_corpus: TF-IDF corpus for training cluster-specific LDA
        dictionary: Gensim dictionary
        num_topics_per_cluster: Number of topics to discover per cluster
        alpha: LDA alpha parameter
        beta: LDA beta parameter
        top_n_words: Number of top words per topic
        coherence_type: Type of coherence ('c_v', 'u_mass', 'c_npmi')
        min_docs_per_cluster: Minimum documents required per cluster
    
    Returns:
        dict with:
            - 'mean_coherence': Average coherence across clusters
            - 'cluster_coherences': List of coherence per cluster
            - 'cluster_sizes': List of document counts per cluster
    """
    from gensim.models import LdaModel
    
    unique_clusters = sorted(set(clusters))
    cluster_coherences = []
    cluster_sizes = []
    
    print(f"\nComputing cluster-wise coherence...")
    print(f"Number of clusters: {len(unique_clusters)}")
    print(f"Topics per cluster: {num_topics_per_cluster}")
    
    for cluster_id in unique_clusters:
        # Get documents in this cluster
        cluster_indices = [i for i, c in enumerate(clusters) if c == cluster_id]
        cluster_sizes.append(len(cluster_indices))
        
        # Adjust number of topics based on cluster size
        # Rule of thumb: at least 20 documents per topic
        max_topics_for_cluster = max(2, len(cluster_indices) // 20)
        adjusted_topics = min(num_topics_per_cluster, max_topics_for_cluster)
        
        if len(cluster_indices) < min_docs_per_cluster:
            print(f"  Cluster {cluster_id}: {len(cluster_indices)} docs (too few, skipping)")
            continue
        
        if adjusted_topics < num_topics_per_cluster:
            print(f"  Cluster {cluster_id}: {len(cluster_indices)} docs, "
                  f"reducing topics from {num_topics_per_cluster} to {adjusted_topics}")
        
        # Get cluster-specific data
        cluster_corpus = [tfidf_corpus[i] for i in cluster_indices]
        cluster_texts = [tokenized_docs[i] for i in cluster_indices]
        
        # Train LDA on this cluster only
        try:
            lda_cluster = LdaModel(
                corpus=cluster_corpus,
                id2word=dictionary,
                num_topics=adjusted_topics,
                alpha=alpha,
                eta=beta,
                passes=20,  # Fewer passes for cluster-specific models
                random_state=42,
                per_word_topics=False  # Disable to avoid memory issues
            )
            
            # Get top words for each topic
            topics = []
            for topic_id in range(adjusted_topics):
                topic_words = lda_cluster.show_topic(topic_id, topn=top_n_words)
                topics.append([word for word, _ in topic_words])
            
            # Compute coherence for this cluster
            cm = CoherenceModel(
                topics=topics,
                texts=cluster_texts,
                dictionary=dictionary,
                coherence=coherence_type
            )
            coherence = cm.get_coherence()
            
            # Check for NaN
            if np.isnan(coherence):
                print(f"  Cluster {cluster_id}: {len(cluster_indices)} docs, coherence = NaN (skipping)")
                continue
            
            cluster_coherences.append(coherence)
            
            print(f"  Cluster {cluster_id}: {len(cluster_indices)} docs, "
                  f"{adjusted_topics} topics, coherence = {coherence:.4f}")
            
        except Exception as e:
            print(f"  Cluster {cluster_id}: Error - {e}")
            continue
    
    if not cluster_coherences:
        print("  Warning: No valid cluster coherences computed!")
        return {
            'mean_coherence': 0.0,
            'cluster_coherences': [],
            'cluster_sizes': cluster_sizes
        }
    
    mean_coherence = np.mean(cluster_coherences)
    
    print(f"\nCluster-wise coherence results:")
    print(f"  Mean coherence: {mean_coherence:.4f}")
    print(f"  Std dev: {np.std(cluster_coherences):.4f}")
    print(f"  Min: {min(cluster_coherences):.4f}")
    print(f"  Max: {max(cluster_coherences):.4f}")
    print(f"  Valid clusters: {len(cluster_coherences)}/{len(unique_clusters)}")
    
    return {
        'mean_coherence': mean_coherence,
        'cluster_coherences': cluster_coherences,
        'cluster_sizes': cluster_sizes,
        'std_coherence': np.std(cluster_coherences)
    }

def compute_elbow_optimal_clusters(embeddings, max_clusters=10):
    """
    Find optimal number of clusters using elbow method
    
    Args:
        embeddings: Feature matrix (N_docs x d)
        max_clusters: Maximum number of clusters to try
    
    Returns:
        optimal_k: Optimal number of clusters
        distortions: List of distortions for each k
    """
    from sklearn.cluster import KMeans
    
    distortions = []
    K_range = range(2, min(max_clusters + 1, len(embeddings) // 10))
    
    print(f"\nFinding optimal clusters using elbow method...")
    print(f"Testing k from {min(K_range)} to {max(K_range)}")
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(embeddings)
        distortions.append(kmeans.inertia_)
        print(f"  k={k}: distortion={kmeans.inertia_:.2f}")
    
    # Find elbow using second derivative
    if len(distortions) >= 3:
        # Compute second derivative
        second_deriv = np.diff(np.diff(distortions))
        # Find maximum curvature (elbow)
        elbow_idx = np.argmax(second_deriv) + 2  # +2 because of double diff
        optimal_k = list(K_range)[elbow_idx]
    else:
        # Default to middle value if not enough points
        optimal_k = list(K_range)[len(K_range) // 2]
    
    print(f"\nOptimal k (elbow method): {optimal_k}")
    
    return optimal_k, distortions
