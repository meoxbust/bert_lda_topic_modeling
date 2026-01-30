"""Evaluate clustering quality - This is where BERT actually matters!

Coherence measures LDA quality.
Clustering metrics measure BERT's contribution.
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
from src.dimensionality_reduction.umap_reducer import UMAPReducer
from src.clustering.kmeans import KMeansClusterer
from src.evaluation.coherence import compute_coherence
from src.pipelines.bert_lda_pipeline import BertLDAPipeline

from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.metrics import calinski_harabasz_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import numpy as np

def evaluate_clustering(features, clusters, true_labels=None, feature_name="Features"):
    """Evaluate clustering quality"""
    print(f"\n{'='*70}")
    print(f"Clustering Evaluation: {feature_name}")
    print(f"{'='*70}")
    
    # Internal metrics (don't need ground truth)
    silhouette = silhouette_score(features, clusters)
    db_score = davies_bouldin_score(features, clusters)
    ch_score = calinski_harabasz_score(features, clusters)
    
    print(f"Silhouette Score:      {silhouette:>8.4f}  (higher is better, range: -1 to 1)")
    print(f"Davies-Bouldin Score:  {db_score:>8.4f}  (lower is better)")
    print(f"Calinski-Harabasz:     {ch_score:>8.1f}  (higher is better)")
    
    # External metrics (need ground truth)
    if true_labels is not None:
        ari = adjusted_rand_score(true_labels, clusters)
        nmi = normalized_mutual_info_score(true_labels, clusters)
        print(f"\nWith Ground Truth:")
        print(f"Adjusted Rand Index:   {ari:>8.4f}  (higher is better, range: -1 to 1)")
        print(f"Normalized Mutual Info:{nmi:>8.4f}  (higher is better, range: 0 to 1)")
    
    return {
        'silhouette': silhouette,
        'davies_bouldin': db_score,
        'calinski_harabasz': ch_score
    }

if __name__ == "__main__":
    print("="*70)
    print("CLUSTERING QUALITY EVALUATION")
    print("This shows where BERT actually makes a difference!")
    print("="*70)
    
    # Load data
    print("\nLoading Reuters-21578 dataset...")
    loader = ReutersLoader(data_dir="data/Reuters-21578", split_type="ModApte")
    docs, topics_labels, df = loader.load_data(subset="train", min_doc_length=50)
    
    # Use subset for faster testing
    test_docs = docs[:2000]
    test_labels = topics_labels[:2000]
    print(f"Using {len(test_docs)} documents")
    
    # Convert multi-label to single-label for evaluation
    single_labels = []
    for label_list in test_labels:
        if label_list and label_list[0]:
            single_labels.append(label_list[0])
        else:
            single_labels.append('unknown')
    
    # Initialize components
    print("\nInitializing pipeline...")
    preprocessor = TextPreprocessor()
    tfidf = TFIDFExtractor(max_features=10000, min_df=5, max_df=0.85)
    lda = LDAModel(num_topics=50, alpha=0.01, beta=0.01, passes=50)
    bert = BERTEmbedder("sentence-transformers/all-MiniLM-L6-v2", normalize=True)
    umap = UMAPReducer(n_neighbors=15, n_components=2, min_dist=0.1)
    clusterer = KMeansClusterer(k=50)
    
    # Run pipeline
    print("\nRunning BERT-LDA pipeline...")
    pipeline = BertLDAPipeline(preprocessor, tfidf, lda, bert, umap, clusterer)
    results = pipeline.run(test_docs)
    
    # Compute coherence (for reference)
    print("\n" + "="*70)
    print("TOPIC COHERENCE (LDA Quality)")
    print("="*70)
    coherence = compute_coherence(
        results["topics"],
        results["clean_docs"],
        results["dictionary"]
    )
    print(f"Coherence Score (C_v): {coherence:.4f}")
    print("(This measures LDA quality, NOT BERT quality)")
    
    # Evaluate clustering on different feature spaces
    print("\n" + "="*70)
    print("CLUSTERING QUALITY (BERT's Contribution)")
    print("="*70)
    
    # 1. LDA features only
    lda_metrics = evaluate_clustering(
        results['lda_features'],
        results['clusters'],
        feature_name="LDA Features Only"
    )
    
    # 2. BERT features only
    bert_metrics = evaluate_clustering(
        results['bert_embeddings'],
        results['clusters'],
        feature_name="BERT Features Only"
    )
    
    # 3. Fused features (LDA + BERT)
    fused_metrics = evaluate_clustering(
        results['fused_features'],
        results['clusters'],
        feature_name="Fused Features (LDA + BERT)"
    )
    
    # 4. After UMAP reduction
    umap_metrics = evaluate_clustering(
        results['reduced_embeddings'],
        results['clusters'],
        feature_name="After UMAP Reduction"
    )
    
    # Summary comparison
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    print(f"{'Feature Space':<25} {'Silhouette':>12} {'Davies-Bouldin':>16} {'Calinski-H':>12}")
    print("-"*70)
    
    print(f"{'LDA Only':<25} {lda_metrics['silhouette']:>12.4f} {lda_metrics['davies_bouldin']:>16.4f} {lda_metrics['calinski_harabasz']:>12.1f}")
    print(f"{'BERT Only':<25} {bert_metrics['silhouette']:>12.4f} {bert_metrics['davies_bouldin']:>16.4f} {bert_metrics['calinski_harabasz']:>12.1f}")
    print(f"{'Fused (LDA+BERT)':<25} {fused_metrics['silhouette']:>12.4f} {fused_metrics['davies_bouldin']:>16.4f} {fused_metrics['calinski_harabasz']:>12.1f}")
    print(f"{'After UMAP':<25} {umap_metrics['silhouette']:>12.4f} {umap_metrics['davies_bouldin']:>16.4f} {umap_metrics['calinski_harabasz']:>12.1f}")
    
    # Analysis
    print("\n" + "="*70)
    print("ANALYSIS")
    print("="*70)
    
    # Compare LDA vs BERT
    bert_improvement = bert_metrics['silhouette'] - lda_metrics['silhouette']
    fusion_improvement = fused_metrics['silhouette'] - lda_metrics['silhouette']
    
    print(f"\nBERT vs LDA:")
    print(f"  Silhouette improvement: {bert_improvement:+.4f}")
    if bert_improvement > 0.05:
        print(f"  ✓ BERT provides significant improvement!")
    elif bert_improvement > 0.02:
        print(f"  ✓ BERT provides moderate improvement")
    else:
        print(f"  ⚠️  BERT provides minimal improvement")
    
    print(f"\nFusion vs LDA:")
    print(f"  Silhouette improvement: {fusion_improvement:+.4f}")
    if fusion_improvement > 0.05:
        print(f"  ✓ Fusion is effective!")
    elif fusion_improvement > 0.02:
        print(f"  ✓ Fusion helps moderately")
    else:
        print(f"  ⚠️  Fusion provides minimal benefit")
    
    # Recommendations
    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)
    
    if bert_improvement < 0.02:
        print("\n⚠️  BERT is not helping much with clustering!")
        print("\nPossible reasons:")
        print("1. LDA features are already good for this dataset")
        print("2. BERT model not suitable for financial/news text")
        print("3. Feature fusion not optimal")
        print("\nWhat to try:")
        print("1. Test domain-specific BERT (financial-bert)")
        print("2. Adjust fusion weights (give more weight to BERT)")
        print("3. Try different BERT models (MPNet, RoBERTa)")
        print("4. Use BERT features only (skip LDA)")
    else:
        print("\n✓ BERT is helping with clustering!")
        print("\nTo improve further:")
        print("1. Try better BERT models (MPNet, RoBERTa)")
        print("2. Fine-tune BERT on Reuters data")
        print("3. Optimize fusion weights")
        print("4. Adjust UMAP parameters")
    
    print("\n" + "="*70)
    print("KEY INSIGHT")
    print("="*70)
    print("Coherence measures LDA topic quality (not affected by BERT)")
    print("Clustering metrics measure overall system quality (affected by BERT)")
    print("\nIf you want to see BERT's impact, look at clustering metrics!")
    print("="*70)
