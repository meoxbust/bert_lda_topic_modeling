# Complete Solution Summary: BERT-LDA Topic Modeling

## Your Journey: From 0.4760 to Proper Evaluation

### Initial Problem
```
Coherence Score: 0.4760
Question: "Why is this so low compared to papers?"
```

---

## Root Causes Identified

### 1. Multi-Label Data Issue ✅ SOLVED
**Problem:** Reuters-21578 is multi-label (documents have multiple topics)
- 47.3% of documents have NO topics
- 44.0% have exactly 1 topic
- 8.7% have 2+ topics (multi-label ambiguity)

**Solution:** Created single-label dataset
- Parsed original SGML files
- Extracted documents with exactly 1 topic
- Filtered to frequent topics (≥20 examples)
- Result: 5,246 train / 2,105 test documents

**Files:**
- `experiments/analy