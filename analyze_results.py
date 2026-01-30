"""Analyze why Reuters results are low"""
import pandas as pd
from pathlib import Path

# Load the training data
data_path = Path("data/Reuters-21578/ModApte_train.csv")
df = pd.read_csv(data_path)

print("=" * 70)
print("REUTERS-21578 DATASET ANALYSIS")
print("=" * 70)

print(f"\nTotal training documents: {len(df)}")
print(f"Documents > 100 chars: {len(df[df['text'].str.len() >= 100])}")

# Analyze topics
all_topics = []
for topics_str in df['topics'].dropna():
    if topics_str:
        all_topics.extend([t.strip() for t in str(topics_str).split(',')])

from collections import Counter
topic_counts = Counter(all_topics)
print(f"\nTotal unique topics: {len(topic_counts)}")
print(f"\nTop 20 most frequent topics:")
for topic, count in topic_counts.most_common(20):
    print(f"  {topic:20s}: {count:4d} documents")

# Document length analysis
doc_lengths = df['text'].str.len()
print(f"\nDocument length statistics:")
print(f"  Mean: {doc_lengths.mean():.0f} chars")
print(f"  Median: {doc_lengths.median():.0f} chars")
print(f"  Min: {doc_lengths.min():.0f} chars")
print(f"  Max: {doc_lengths.max():.0f} chars")

# Word count analysis
word_counts = df['text'].str.split().str.len()
print(f"\nWord count statistics:")
print(f"  Mean: {word_counts.mean():.0f} words")
print(f"  Median: {word_counts.median():.0f} words")

print("\n" + "=" * 70)
print("KEY ISSUES IDENTIFIED:")
print("=" * 70)
print("\n1. DATASET SIZE: You're using only 2000 documents")
print(f"   - Full training set has: {len(df)} documents")
print("   - Papers typically use the full dataset")

print("\n2. NUMBER OF TOPICS: You're using 10-20 topics")
print(f"   - Reuters has {len(topic_counts)} unique topics")
print("   - Papers often use 50-100 topics for Reuters")

print("\n3. LDA PARAMETERS:")
print("   - Your alpha='auto', beta=0.1, passes=20")
print("   - Papers typically use: alpha=0.01, beta=0.01, passes=50-100")

print("\n4. TF-IDF FILTERING:")
print("   - Your max_features=5000 might be too restrictive")
print("   - Try 10000-20000 for better vocabulary coverage")

print("\n5. PREPROCESSING:")
print("   - Check if you're removing too many words")
print("   - Reuters documents are short, aggressive filtering hurts")

print("\n" + "=" * 70)
