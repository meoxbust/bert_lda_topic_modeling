# How to Improve BERT-LDA Results

## Current Status

Your cluster-wise coherence: **~0.46-0.49**

This is actually **reasonable** for the 20 Newsgroups dataset, but here's how to improve it.

---

## Priority 1: Data Quality (HIGHEST IMPACT)

### 1.1 Use Single-Label Data ✅ (Already Done)
```python
# You already did this for Reuters
# For 20 Newsgroups, it's already single-label
```

### 1.2 Filter Short Documents
**Problem:** Short docs have less context → lower coherence

```python
# Add to preprocessing
min_doc_length = 200  # characters
docs = [doc for doc in docs if len(doc) >= min_doc_l