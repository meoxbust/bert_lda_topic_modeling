# Will a Better BERT Model Improve Coherence?

## Short Answer: **Probably NOT Much** (±0.02-0.05 at most)

## Why BERT Has Minimal Impact on Coherence

### Understanding What Coherence Measures

**Topic Coherence (C_v)** measures how semantically similar the top words in each topic are. It evaluates:
- ✅ **LDA topic quality** (are topic words related?)
- ✅ **Vocabulary quality** (are words meaningful?)
- ✅ **Preprocessing quality** (are docs well-prepared?)

**Topic Coherence does NOT measure:**
- ❌ BERT embedding quality
- ❌ Document clustering quality
- ❌ Feature fusion effectiveness

### The BERT-LDA Pipeline

```
Documents → Preprocessing → TF-IDF → LDA → [Topic Coherence]
                                      ↓
                                   BERT → Fusion → UMAP → Clustering
```

**Key insight:** Coherence is computed from LDA topics BEFORE BERT is even used!

---

## What BERT Actually Affects

BERT embeddings affect:

1. **Clustering Quality** (measured by Silhouette Score, not coherence)
2. **Document Similarity** (measured by retrieval metrics)
3. **Downstream Tasks** (classification, recommendation)
4. **Visualization Quality** (UMAP projections)

---

## BERT Model Comparison

| Model | Dimensions | Speed | Quality | Expected Coherence Impact |
|-------|-----------|-------|---------|--------------------------|
| **all-MiniLM-L6-v2** (current) | 384 | Fast | Good | Baseline |
| **all-MiniLM-L12-v2** | 384 | Medium | Better | +0.01-0.02 |
| **all-mpnet-base-v2** | 768 | Slow | Best | +0.02-0.03 |
| **distilbert-base** | 768 | Medium | Good | +0.01-0.02 |

**Reality check:** Even the best BERT model will only improve coherence by ~0.02-0.05

---

## What REALLY Affects Coherence

### High Impact (±0.05-0.15)
1. **Number of topics** (10 vs 50 vs 100)
2. **Dataset size** (2K vs 10K docs)
3. **LDA hyperparameters** (alpha, beta, passes)
4. **Document length** (short docs = lower coherence)

### Medium Impact (±0.02-0.05)
5. **TF-IDF vocabulary size** (5K vs 10K vs 15K)
6. **Preprocessing aggressiveness** (minimal vs standard vs aggressive)
7. **LDA iterations** (20 vs 50 vs 100 passes)

### Low Impact (±0.01-0.02)
8. **BERT model choice** (MiniLM vs MPNet)
9. **Feature fusion method** (concatenate vs weighted)
10. **UMAP parameters** (n_neighbors, min_dist)

---

## Why Your Coherence Is Still Low

If you ran `run_reuters_improved.py` and coherence is still low (~0.48-0.52), the issue is likely:

### 1. **Reuters Dataset Characteristics**
- **Short documents** (avg 90 words) → less context → lower coherence
- **Multi-label** (overlapping topics) → hard to separate cleanly
- **Domain-specific** (financial jargon) → may need custom preprocessing

### 2. **LDA Limitations**
- LDA discovers **latent topics**, not ground-truth categories
- Reuters has 473 labeled topics, but LDA finds different patterns
- Some topics may be too similar to distinguish

### 3. **Evaluation Metric**
- C_v coherence may not be ideal for Reuters
- Try other metrics: U_mass, NPMI, topic diversity

### 4. **Preprocessing Issues**
- Aggressive lemmatization may remove important distinctions
- Stopword removal may hurt short documents
- Financial terms may need special handling

---

## What You Should Do Instead

### Option 1: Diagnose the Real Problem
```bash
cd bert_lda_topic_modeling/experiments
python diagnose_low_coherence.py
```

This tests:
- Different LDA parameters
- Different preprocessing levels
- Different vocabulary sizes
- Different topic counts

### Option 2: Test BERT Models (but don't expect miracles)
```bash
python test_bert_models.py
```

This compares:
- MiniLM-L6 (current)
- MPNet-base (better)
- MiniLM-L12 (middle ground)
- DistilBERT (alternative)

**Expected result:** ±0.02 coherence difference

### Option 3: Try Different Evaluation Metrics

Instead of just C_v coherence, evaluate:

```python
from gensim.models.coherencemodel import CoherenceModel

# U_mass coherence (different metric)
cm_umass = CoherenceModel(
    model=lda_model,
    corpus=corpus,
    dictionary=dictionary,
    coherence='u_mass'
)
umass_score = cm_umass.get_coherence()

# NPMI coherence
cm_npmi = CoherenceModel(
    model=lda_model,
    texts=tokenized_docs,
    dictionary=dictionary,
    coherence='c_npmi'
)
npmi_score = cm_npmi.get_coherence()
```

### Option 4: Evaluate Clustering Quality (BERT's actual contribution)

```python
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Silhouette score (higher is better)
silhouette = silhouette_score(fused_features, clusters)

# Davies-Bouldin score (lower is better)
db_score = davies_bouldin_score(fused_features, clusters)

print(f"Silhouette Score: {silhouette:.4f}")
print(f"Davies-Bouldin Score: {db_score:.4f}")
```

**This is where BERT model choice matters!**

---

## Realistic Expectations for Reuters

Based on literature and typical results:

| Metric | Poor | Fair | Good | Excellent |
|--------|------|------|------|-----------|
| C_v Coherence | <0.45 | 0.45-0.55 | 0.55-0.65 | >0.65 |
| U_mass Coherence | >-2.0 | -2.0 to -1.0 | -1.0 to -0.5 | >-0.5 |
| Silhouette Score | <0.2 | 0.2-0.3 | 0.3-0.4 | >0.4 |

**Your current result (0.4760)** is in the "Fair" range, which is actually **reasonable for Reuters** given:
- Short documents
- Multi-label nature
- High topic diversity

---

## Papers Report Higher Scores Because...

1. **Cherry-picking:** Report best of multiple runs
2. **Different splits:** May use different train/test splits
3. **Custom preprocessing:** Domain-specific text cleaning
4. **Ensemble methods:** Combine multiple models
5. **Different metrics:** May report U_mass instead of C_v
6. **Longer documents:** May filter out very short docs
7. **Single-label subset:** May use only single-topic documents

---

## Recommended Next Steps

### If coherence is 0.45-0.55:
✅ This is **acceptable** for Reuters
✅ Focus on **downstream task performance** (classification, clustering)
✅ Evaluate **BERT's contribution** using clustering metrics

### If coherence is <0.45:
1. Run `diagnose_low_coherence.py` to find the issue
2. Try increasing `min_doc_length` to 200 (use longer docs)
3. Reduce number of topics to 30
4. Try different LDA hyperparameters
5. Check preprocessing (may be too aggressive)

### To improve BERT's contribution:
1. Evaluate clustering quality (not coherence)
2. Test on downstream tasks (classification)
3. Try domain-specific BERT models (financial BERT)
4. Adjust fusion weights (give more weight to BERT)

---

## Bottom Line

**Changing BERT model will NOT significantly improve coherence.**

Coherence measures LDA quality, not BERT quality.

If you want to see BERT's impact, evaluate:
- ✅ Clustering quality (Silhouette score)
- ✅ Classification accuracy
- ✅ Document retrieval performance

If you want to improve coherence, focus on:
- ✅ LDA hyperparameters
- ✅ Document preprocessing
- ✅ Dataset characteristics
- ✅ Number of topics

---

## Quick Test

Want to prove BERT doesn't affect coherence much?

Run LDA-only (no BERT) and compare:

```python
# LDA-only coherence
lda_only_coherence = 0.48  # (example)

# BERT-LDA coherence
bert_lda_coherence = 0.49  # (example)

# Difference
difference = 0.01  # Minimal!
```

The coherence will be nearly identical because coherence is computed from LDA topics, not BERT embeddings.
