"""Compare BERT-LDA performance on 20Newsgroups vs Reuters-21578"""
import sys
from pathlib import Path
import time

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

def run_experiment(dataset_name, docs, num_topics=20, max_docs=1500):
    """Run BERT-LDA experiment on a dataset"""
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {dataset_name}")
    print(f"{'='*60}")
    
    # Limit documents for fair comparison
    if len(docs) > max_docs:
        docs = docs[:max_docs]
        print(f"Using {max_docs} documents for comparison")
    
    print(f"Documents: {len(docs)}")
    print(f"Average length: {sum(len(doc) for doc in docs) / len(docs):.0f} chars")
    
    # Initialize components
    preprocessor = TextPreprocessor()
    tfidf = TFIDFExtractor(max_features=3000, min_df=2, max_df=0.9)
    lda = LDAModel(num_topics=num_topics, alpha='auto', beta=0.1, passes=15)
    bert = BERTEmbedder("sentence-transformers/all-MiniLM-L6-v2", normalize=True)
    umap = UMAPReducer(n_neighbors=15, n_components=2, min_dist=0.1)
    clusterer = KMeansClusterer(k=num_topics)
    
    pipeline = BertLDAPipeline(preprocessor, tfidf, lda, bert, umap, clusterer)
    
    # Run pipeline
    start_time = time.time()
    results = pipeline.run(docs)
    runtime = time.time() - start_time
    
    # Evaluate
    coherence_score = compute_coherence(
        results["topics"],
        results["clean_docs"],
        results["dictionary"]
    )
    
    # Display top topics
    print(f"\nTop 5 discovered topics:")
    for i, topic_words in enumerate(results["topics"][:5]):
        print(f"  Topic {i+1}: {', '.join(topic_words[:6])}")
    
    return {
        'dataset': dataset_name,
        'num_docs': len(docs),
        'num_topics': len(results["topics"]),
        'coherence': coherence_score,
        'vocab_size': len(results["dictionary"]),
        'runtime': runtime,
        'clusters': len(set(results['clusters'])),
        'lda_dims': results['lda_features'].shape[1],
        'bert_dims': results['bert_embeddings'].shape[1]
    }

if __name__ == "__main__":
    print("BERT-LDA Dataset Comparison")
    print("Comparing 20Newsgroups vs Reuters-21578")
    
    results = []
    
    # Experiment 1: 20Newsgroups
    try:
        from datasets import load_dataset
        print("\nLoading 20Newsgroups...")
        dataset = load_dataset("SetFit/20_newsgroups", split="train")
        ng_docs = dataset["text"]
        
        ng_results = run_experiment("20Newsgroups", ng_docs, num_topics=20, max_docs=1500)
        results.append(ng_results)
        
    except Exception as e:
        print(f"Error loading 20Newsgroups: {e}")
    
    # Experiment 2: Reuters-21578
    try:
        print("\nLoading Reuters-21578...")
        loader = ReutersLoader(data_dir="../data/Reuters-21578", split_type="ModApte")
        reuters_docs, _, _ = loader.load_data(subset="train", min_doc_length=100)
        
        reuters_results = run_experiment("Reuters-21578", reuters_docs, num_topics=15, max_docs=1500)
        results.append(reuters_results)
        
    except Exception as e:
        print(f"Error loading Reuters-21578: {e}")
    
    # Comparison summary
    if len(results) >= 2:
        print(f"\n{'='*80}")
        print("COMPARISON SUMMARY")
        print(f"{'='*80}")
        print(f"{'Metric':<20} {'20Newsgroups':<15} {'Reuters-21578':<15} {'Winner':<10}")
        print("-" * 80)
        
        metrics = [
            ('Documents', 'num_docs', 'higher'),
            ('Coherence Score', 'coherence', 'higher'),
            ('Vocabulary Size', 'vocab_size', 'higher'),
            ('Runtime (sec)', 'runtime', 'lower'),
            ('Topics Found', 'num_topics', 'equal'),
            ('Clusters', 'clusters', 'equal')
        ]
        
        for metric_name, key, better in metrics:
            val1 = results[0][key]
            val2 = results[1][key]
            
            if better == 'higher':
                winner = "20NG" if val1 > val2 else "Reuters" if val2 > val1 else "Tie"
            elif better == 'lower':
                winner = "20NG" if val1 < val2 else "Reuters" if val2 < val1 else "Tie"
            else:
                winner = "Tie"
            
            if key == 'coherence':
                print(f"{metric_name:<20} {val1:<15.4f} {val2:<15.4f} {winner:<10}")
            elif key == 'runtime':
                print(f"{metric_name:<20} {val1:<15.1f} {val2:<15.1f} {winner:<10}")
            else:
                print(f"{metric_name:<20} {val1:<15} {val2:<15} {winner:<10}")
        
        print("=" * 80)
        
        # Recommendations
        print("\nRECOMMENDations:")
        if results[0]['coherence'] > results[1]['coherence']:
            print("• 20Newsgroups shows better topic coherence")
        else:
            print("• Reuters-21578 shows better topic coherence")
            
        print("• Both datasets are suitable for BERT-LDA experiments")
        print("• Reuters-21578 has more business/financial topics")
        print("• 20Newsgroups has more diverse discussion topics")
    
    else:
        print("Could not load both datasets for comparison")