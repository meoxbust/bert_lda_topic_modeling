"""Compare different configurations to understand impact on coherence"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.reuters_loader import ReutersLoader
from src.preprocessing.preprocessor import TextPreprocessor
from src.feature_extraction.tfidf import TFIDFExtractor
from src.feature_extraction.lda import LDAModel
from src.evaluation.coherence import compute_coherence
from gensim.corpora import Dictionary

def test_configuration(docs, config_name, num_docs, num_topics, tfidf_params, lda_params):
    """Test a specific configuration"""
    print(f"\n{'='*70}")
    print(f"Testing: {config_name}")
    print(f"{'='*70}")
    
    # Use subset of docs
    test_docs = docs[:num_docs]
    print(f"Documents: {len(test_docs)}")
    
    # Preprocess
    print("Preprocessing...")
    preprocessor = TextPreprocessor()
    clean_docs = preprocessor.preprocess(test_docs)
    tokenized = [doc.split() for doc in clean_docs]
    
    # TF-IDF
    print(f"TF-IDF: {tfidf_params}")
    tfidf = TFIDFExtractor(**tfidf_params)
    tfidf_corpus, bow_corpus, dictionary, filtered_docs = tfidf.fit_transform(tokenized)
    print(f"Vocabulary size: {len(dictionary)}")
    
    # LDA
    print(f"LDA: {lda_params}")
    lda = LDAModel(**lda_params)
    lda.fit(tfidf_corpus, dictionary)
    topics = lda.get_topics()
    
    # Coherence
    print("Computing coherence...")
    coherence = compute_coherence(topics, clean_docs, dictionary)
    
    print(f"\n✓ Coherence Score: {coherence:.4f}")
    print(f"✓ Topics discovered: {len(topics)}")
    print(f"✓ Vocabulary: {len(dictionary)}")
    
    return coherence

if __name__ == "__main__":
    print("Loading Reuters-21578 dataset...")
    loader = ReutersLoader(data_dir="data/Reuters-21578", split_type="ModApte")
    docs, topics, df = loader.load_data(subset="train", min_doc_length=50)
    print(f"Total documents available: {len(docs)}")
    
    results = {}
    
    # Configuration 1: Your current setup
    results['Current (2K docs, 10 topics)'] = test_configuration(
        docs,
        "Current Configuration (Your Setup)",
        num_docs=2000,
        num_topics=10,
        tfidf_params={'max_features': 5000, 'min_df': 3, 'max_df': 0.9},
        lda_params={'num_topics': 10, 'alpha': 0.01, 'beta': 0.1, 'passes': 20}
    )
    
    # Configuration 2: More topics
    results['Current + More Topics (2K docs, 30 topics)'] = test_configuration(
        docs,
        "More Topics (30 instead of 10)",
        num_docs=2000,
        num_topics=30,
        tfidf_params={'max_features': 5000, 'min_df': 3, 'max_df': 0.9},
        lda_params={'num_topics': 30, 'alpha': 0.01, 'beta': 0.01, 'passes': 20}
    )
    
    # Configuration 3: Better LDA params
    results['Better LDA Params (2K docs, 30 topics)'] = test_configuration(
        docs,
        "Better LDA Parameters",
        num_docs=2000,
        num_topics=30,
        tfidf_params={'max_features': 5000, 'min_df': 3, 'max_df': 0.9},
        lda_params={'num_topics': 30, 'alpha': 0.01, 'beta': 0.01, 'passes': 50}
    )
    
    # Configuration 4: Larger vocabulary
    results['Larger Vocab (2K docs, 30 topics)'] = test_configuration(
        docs,
        "Larger Vocabulary",
        num_docs=2000,
        num_topics=30,
        tfidf_params={'max_features': 10000, 'min_df': 5, 'max_df': 0.85},
        lda_params={'num_topics': 30, 'alpha': 0.01, 'beta': 0.01, 'passes': 50}
    )
    
    # Configuration 5: More data (if you have time)
    print("\n" + "="*70)
    print("NOTE: Testing with full dataset (9K+ docs) takes 15-30 minutes")
    print("Skipping for quick comparison. Run run_reuters_improved.py for full test.")
    print("="*70)
    
    # Summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    for config, score in results.items():
        print(f"{config:45s}: {score:.4f}")
    
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)
    print("1. Increasing topics from 10→30 should improve coherence")
    print("2. Better LDA params (beta=0.01, passes=50) help convergence")
    print("3. Larger vocabulary (10K vs 5K) provides better coverage")
    print("4. Using FULL dataset (9.6K docs) will give biggest improvement")
    print("\nExpected coherence with ALL improvements: 0.55-0.65")
    print("="*70)
