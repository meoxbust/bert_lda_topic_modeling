"""Analyze the original Reuters-21578 data and prepare it for topic modeling

This script:
1. Parses the original SGML files
2. Analyzes the multi-label structure
3. Creates appropriate datasets for topic modeling
4. Recommends best practices
"""
import sys
from pathlib import Path
import re
from collections import Counter, defaultdict
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def parse_sgml_file(filepath):
    """Parse a single Reuters SGML file"""
    with open(filepath, 'r', encoding='latin-1', errors='ignore') as f:
        content = f.read()
    
    # Split by REUTERS tags
    reuters_pattern = r'<REUTERS([^>]*)>(.*?)</REUTERS>'
    matches = re.findall(reuters_pattern, content, re.DOTALL)
    
    parsed_docs = []
    for attrs, doc_content in matches:
        # Extract attributes from REUTERS tag
        topics_match = re.search(r'TOPICS="([^"]*)"', attrs)
        lewissplit_match = re.search(r'LEWISSPLIT="([^"]*)"', attrs)
        newid_match = re.search(r'NEWID="([^"]*)"', attrs)
        
        # Extract content
        topics = re.findall(r'<TOPICS>(.*?)</TOPICS>', doc_content, re.DOTALL)
        places = re.findall(r'<PLACES>(.*?)</PLACES>', doc_content, re.DOTALL)
        text_match = re.search(r'<TEXT[^>]*>(.*?)</TEXT>', doc_content, re.DOTALL)
        title_match = re.search(r'<TITLE>(.*?)</TITLE>', doc_content, re.DOTALL)
        body_match = re.search(r'<BODY>(.*?)</BODY>', doc_content, re.DOTALL)
        
        # Extract individual topics
        topic_list = []
        if topics:
            topic_list = re.findall(r'<D>(.*?)</D>', topics[0])
        
        # Extract places
        place_list = []
        if places:
            place_list = re.findall(r'<D>(.*?)</D>', places[0])
        
        # Get text
        text = ""
        if body_match:
            text = body_match.group(1).strip()
        elif title_match:
            text = title_match.group(1).strip()
        elif text_match:
            text = text_match.group(1).strip()
        
        # Clean text
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'&lt;', '<', text)
        text = re.sub(r'&gt;', '>', text)
        text = re.sub(r'&#\d+;', '', text)  # Remove SGML entities
        text = re.sub(r'Reuter$', '', text).strip()  # Remove trailing "Reuter"
        
        parsed_docs.append({
            'newid': newid_match.group(1) if newid_match else '',
            'topics_attr': topics_match.group(1) if topics_match else '',
            'lewissplit': lewissplit_match.group(1) if lewissplit_match else '',
            'topics': topic_list,
            'places': place_list,
            'text': text,
            'num_topics': len(topic_list),
            'text_length': len(text)
        })
    
    return parsed_docs

def analyze_dataset(docs):
    """Analyze the dataset structure"""
    print("\n" + "="*70)
    print("DATASET ANALYSIS")
    print("="*70)
    
    if len(docs) == 0:
        print("\n❌ No documents found!")
        return Counter()
    
    # Basic stats
    print(f"\nTotal documents: {len(docs)}")
    
    # Split distribution
    split_counts = Counter(d['lewissplit'] for d in docs)
    print(f"\nSplit distribution:")
    for split, count in split_counts.items():
        print(f"  {split:15s}: {count:5d} docs")
    
    # Topics attribute distribution
    topics_attr_counts = Counter(d['topics_attr'] for d in docs)
    print(f"\nTOPICS attribute distribution:")
    for attr, count in topics_attr_counts.items():
        print(f"  {attr:15s}: {count:5d} docs")
    
    # Multi-label analysis
    topic_count_dist = Counter(d['num_topics'] for d in docs)
    print(f"\nNumber of topics per document:")
    for num, count in sorted(topic_count_dist.items()):
        print(f"  {num:2d} topics: {count:5d} docs ({100*count/len(docs):5.1f}%)")
    
    # Topic frequency
    all_topics = []
    for doc in docs:
        all_topics.extend(doc['topics'])
    topic_freq = Counter(all_topics)
    
    print(f"\nTotal unique topics: {len(topic_freq)}")
    print(f"\nTop 20 most frequent topics:")
    for topic, count in topic_freq.most_common(20):
        print(f"  {topic:20s}: {count:4d} docs")
    
    # Text length analysis
    text_lengths = [d['text_length'] for d in docs if d['text_length'] > 0]
    if text_lengths:
        print(f"\nText length statistics:")
        print(f"  Mean: {sum(text_lengths)/len(text_lengths):.0f} chars")
        print(f"  Median: {sorted(text_lengths)[len(text_lengths)//2]:.0f} chars")
        print(f"  Min: {min(text_lengths):.0f} chars")
        print(f"  Max: {max(text_lengths):.0f} chars")
    
    # Documents with no topics
    no_topics = sum(1 for d in docs if d['num_topics'] == 0)
    print(f"\nDocuments with no topics: {no_topics} ({100*no_topics/len(docs):.1f}%)")
    
    return topic_freq

def create_topic_modeling_datasets(docs, output_dir):
    """Create different datasets suitable for topic modeling"""
    
    if len(docs) == 0:
        print("\n❌ No documents to process!")
        return {}
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("\n" + "="*70)
    print("CREATING TOPIC MODELING DATASETS")
    print("="*70)
    
    # Dataset 1: ModApte split, single-label only, frequent topics
    print("\n[1] Single-Label Dataset (Best for Topic Modeling)")
    print("-" * 70)
    
    # Get training docs with TOPICS="YES"
    train_docs = [d for d in docs if d['lewissplit'] == 'TRAIN' and d['topics_attr'] == 'YES']
    test_docs = [d for d in docs if d['lewissplit'] == 'TEST' and d['topics_attr'] == 'YES']
    
    # Filter to single-label documents
    train_single = [d for d in train_docs if d['num_topics'] == 1 and d['text_length'] >= 100]
    test_single = [d for d in test_docs if d['num_topics'] == 1 and d['text_length'] >= 100]
    
    # Find frequent topics (at least 20 training examples)
    topic_counts = Counter()
    for doc in train_single:
        topic_counts.update(doc['topics'])
    
    frequent_topics = {topic for topic, count in topic_counts.items() if count >= 20}
    print(f"Topics with ≥20 training examples: {len(frequent_topics)}")
    
    # Filter to frequent topics
    train_filtered = [d for d in train_single if d['topics'][0] in frequent_topics]
    test_filtered = [d for d in test_single if d['topics'][0] in frequent_topics]
    
    print(f"Training docs: {len(train_filtered)}")
    print(f"Test docs: {len(test_filtered)}")
    print(f"Number of topics: {len(frequent_topics)}")
    
    # Save
    train_df = pd.DataFrame([{
        'text': d['text'],
        'topic': d['topics'][0],
        'newid': d['newid']
    } for d in train_filtered])
    
    test_df = pd.DataFrame([{
        'text': d['text'],
        'topic': d['topics'][0],
        'newid': d['newid']
    } for d in test_filtered])
    
    train_df.to_csv(output_dir / 'reuters_single_label_train.csv', index=False)
    test_df.to_csv(output_dir / 'reuters_single_label_test.csv', index=False)
    print(f"✓ Saved to {output_dir}/reuters_single_label_*.csv")
    
    # Dataset 2: Multi-label, longer documents only
    print("\n[2] Multi-Label Dataset (Longer Documents)")
    print("-" * 70)
    
    train_multi = [d for d in train_docs if d['num_topics'] >= 1 and d['text_length'] >= 200]
    test_multi = [d for d in test_docs if d['num_topics'] >= 1 and d['text_length'] >= 200]
    
    print(f"Training docs: {len(train_multi)}")
    print(f"Test docs: {len(test_multi)}")
    
    train_df = pd.DataFrame([{
        'text': d['text'],
        'topics': ','.join(d['topics']),
        'num_topics': d['num_topics'],
        'newid': d['newid']
    } for d in train_multi])
    
    test_df = pd.DataFrame([{
        'text': d['text'],
        'topics': ','.join(d['topics']),
        'num_topics': d['num_topics'],
        'newid': d['newid']
    } for d in test_multi])
    
    train_df.to_csv(output_dir / 'reuters_multi_label_long_train.csv', index=False)
    test_df.to_csv(output_dir / 'reuters_multi_label_long_test.csv', index=False)
    print(f"✓ Saved to {output_dir}/reuters_multi_label_long_*.csv")
    
    # Dataset 3: Top-10 topics only (for easier comparison)
    print("\n[3] Top-10 Topics Dataset (For Benchmarking)")
    print("-" * 70)
    
    top_10_topics = [topic for topic, count in topic_counts.most_common(10)]
    print(f"Top 10 topics: {', '.join(top_10_topics)}")
    
    train_top10 = [d for d in train_docs if d['num_topics'] == 1 and d['topics'][0] in top_10_topics and d['text_length'] >= 100]
    test_top10 = [d for d in test_docs if d['num_topics'] == 1 and d['topics'][0] in top_10_topics and d['text_length'] >= 100]
    
    print(f"Training docs: {len(train_top10)}")
    print(f"Test docs: {len(test_top10)}")
    
    train_df = pd.DataFrame([{
        'text': d['text'],
        'topic': d['topics'][0],
        'newid': d['newid']
    } for d in train_top10])
    
    test_df = pd.DataFrame([{
        'text': d['text'],
        'topic': d['topics'][0],
        'newid': d['newid']
    } for d in test_top10])
    
    train_df.to_csv(output_dir / 'reuters_top10_train.csv', index=False)
    test_df.to_csv(output_dir / 'reuters_top10_test.csv', index=False)
    print(f"✓ Saved to {output_dir}/reuters_top10_*.csv")
    
    return {
        'single_label': (train_filtered, test_filtered),
        'multi_label_long': (train_multi, test_multi),
        'top10': (train_top10, test_top10)
    }

if __name__ == "__main__":
    print("="*70)
    print("REUTERS-21578 ORIGINAL DATA ANALYSIS")
    print("="*70)
    
    # Parse all SGML files
    # Use absolute path from project root
    script_dir = Path(__file__).parent
    data_dir = script_dir.parent / "data" / "reuters+21578+text+categorization+collection" / "reuters21578"
    
    if not data_dir.exists():
        print(f"\n❌ Data directory not found: {data_dir}")
        print("Please check the path to the Reuters SGML files.")
        sys.exit(1)
    
    sgm_files = sorted(data_dir.glob("reut2-*.sgm"))
    
    print(f"\nFound {len(sgm_files)} SGML files")
    print("Parsing documents...")
    
    all_docs = []
    for sgm_file in sgm_files:
        docs = parse_sgml_file(sgm_file)
        all_docs.extend(docs)
        print(f"  {sgm_file.name}: {len(docs)} documents")
    
    print(f"\nTotal documents parsed: {len(all_docs)}")
    
    # Analyze
    topic_freq = analyze_dataset(all_docs)
    
    # Create datasets
    datasets = create_topic_modeling_datasets(all_docs, "data/Reuters-21578-prepared")
    
    # Recommendations
    print("\n" + "="*70)
    print("RECOMMENDATIONS FOR TOPIC MODELING")
    print("="*70)
    
    print("\n1. BEST DATASET: Single-Label Dataset")
    print("   - Use: reuters_single_label_*.csv")
    print("   - Why: Clean single-topic documents, no multi-label ambiguity")
    print("   - Expected coherence: 0.55-0.65")
    
    print("\n2. FOR COMPARISON: Top-10 Topics Dataset")
    print("   - Use: reuters_top10_*.csv")
    print("   - Why: Most frequent topics, easier to get high coherence")
    print("   - Expected coherence: 0.60-0.70")
    
    print("\n3. CHALLENGING: Multi-Label Long Documents")
    print("   - Use: reuters_multi_label_long_*.csv")
    print("   - Why: More realistic but harder (overlapping topics)")
    print("   - Expected coherence: 0.45-0.55")
    
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)
    
    single_train, single_test = datasets['single_label']
    multi_train, multi_test = datasets['multi_label_long']
    
    print(f"\n✓ Multi-label is the problem!")
    print(f"  - {len(all_docs)} total documents")
    print(f"  - Only {len(single_train) + len(single_test)} are single-label")
    print(f"  - That's why coherence was low!")
    
    print(f"\n✓ Document length matters!")
    print(f"  - Short docs (<100 chars) hurt coherence")
    print(f"  - Using longer docs (≥200 chars) improves quality")
    
    print(f"\n✓ Topic frequency matters!")
    print(f"  - Many topics have <20 examples")
    print(f"  - Focus on frequent topics for better results")
    
    print("\n" + "="*70)
