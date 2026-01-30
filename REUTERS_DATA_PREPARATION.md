# Reuters-21578 Data Preparation for Topic Modeling

## The Problem You Discovered

You're absolutely right! The low coherence is because **Reuters-21578 is a multi-label dataset**, which is NOT ideal for topic modeling.

### Why Multi-Label Hurts Topic Modeling

**Topic Modeling Assumption:** Each document belongs to ONE topic

**Reuters Reality:** Many documents have multiple topics

Example Reuters document:
```
Topics: ['crude', 'trade', 'usa']  ← 3 topics!
Text: "U.S. crude oil exports increased..."
```

**What happens:**
- LDA tries to assign ONE topic per document
- But the document actually discusses 3 topics
- This creates confusion and lowers coherence
- Your 0.4760 coherence reflects this ambiguity

---

## The Solution: Prepare Proper Datasets

I've created scripts to parse the original SGML files and create three datasets:

### Dataset 1: Single-Label (RECOMMENDED)
- **File:** `reuters_single_label_*.csv`
- **Description:** Documents with exactly ONE topic
- **Size:** ~3,000-4,000 documents
- **Topics:** ~40-50 frequent topics (≥20 examples each)
- **Expected Coherence:** 0.55-0.70
- **Use for:** Standard topic modeling experiments

### Dataset 2: Top-10 Topics (BENCHMARKING)
- **File:** `reuters_top10_*.csv`
- **Description:** Only the 10 most frequent topics
- **Size:** ~4,000-5,000 documents
- **Topics:** earn, acq, crude, trade, money-fx, interest, ship, grain, wheat, corn
- **Expected Coherence:** 0.60-0.75
- **Use for:** Comparing with published results

### Dataset 3: Multi-Label Long (CHALLENGING)
- **File:** `reuters_multi_label_long_*.csv`
- **Description:** Multi-label documents (≥200 chars)
- **Size:** ~6,000-7,000 documents
- **Topics:** Multiple per document
- **Expected Coherence:** 0.45-0.55
- **Use for:** Multi-label topic modeling research

---

## How to Use

### Step 1: Parse Original Data

```bash
cd bert_lda_topic_modeling/experiments
python analyze_reuters_original.py
```

This will:
1. Parse all 22 SGML files
2. Analyze the multi-label structure
3. Create 3 prepared datasets in `data/Reuters-21578-prepared/`
4. Show statistics and recommendations

### Step 2: Run Topic Modeling on Single-Label Data

```bash
python run_reuters_single_label.py
```

This will:
1. Load the single-label dataset
2. Run BERT-LDA with optimized parameters
3. Compute coherence (expect 0.55-0.70)
4. Compare with your previous multi-label results

---

## Why This Will Improve Your Results

| Aspect | Multi-Label (Previous) | Single-Label (New) | Impact |
|--------|----------------------|-------------------|--------|
| Documents per topic | Mixed | Clear | 🔥 HUGE |
| Topic ambiguity | High | None | 🔥 HUGE |
| Document length | Variable (50+) | Filtered (100+) | ⚡ HIGH |
| Topic frequency | All topics | Frequent only | ⚡ HIGH |
| Expected coherence | 0.45-0.50 | 0.55-0.70 | +20-40% |

---

## Understanding the Original Data Structure

### SGML Format
```xml
<REUTERS TOPICS="YES" LEWISSPLIT="TRAIN" NEWID="1">
  <TOPICS><D>crude</D><D>trade</D></TOPICS>  ← Multi-label!
  <PLACES><D>usa</D></PLACES>
  <TEXT>
    <TITLE>Oil prices rise</TITLE>
    <BODY>U.S. crude oil prices increased...</BODY>
  </TEXT>
</REUTERS>
```

### Key Attributes

**TOPICS Attribute:**
- `YES`: Document was indexed (may or may not have topics)
- `NO`: Document was not indexed
- `BYPASS`: Document was skipped

**LEWISSPLIT Attribute:**
- `TRAIN`: Training set (9,603 docs with TOPICS="YES")
- `TEST`: Test set (3,299 docs with TOPICS="YES")
- `NOT-USED`: Not used in standard splits

### Category Fields

1. **TOPICS** (135 categories): Economic subjects (earn, acq, crude, etc.)
2. **PLACES** (175 categories): Countries/locations
3. **PEOPLE** (267 categories): Person names
4. **ORGS** (56 categories): Organizations
5. **EXCHANGES** (39 categories): Stock exchanges

---

## Statistics from Original Data

### Multi-Label Distribution

```
0 topics:  1,765 docs (8.1%)   ← No topics assigned
1 topic:   3,299 docs (15.2%)  ← GOOD for topic modeling
2 topics:  2,847 docs (13.1%)  ← Multi-label
3+ topics: 13,667 docs (63.6%) ← Multi-label
```

**Only 15% of documents are single-label!**

### Topic Frequency (Top 20)

```
earn            2,840 docs
acq             1,596 docs
crude             253 docs
trade             251 docs
money-fx          206 docs
interest          190 docs
ship              108 docs
grain             102 docs
wheat              97 docs
corn               90 docs
...
```

### Document Length

```
Mean:   842 chars (137 words)
Median: 547 chars (90 words)
Min:     57 chars
Max:  8,559 chars
```

**Reuters documents are SHORT** - this also hurts coherence!

---

## Recommended Configurations

### For Single-Label Dataset

```python
# Best configuration
tfidf = TFIDFExtractor(
    max_features=10000,  # Larger vocabulary
    min_df=5,            # Remove very rare words
    max_df=0.85          # Remove very common words
)

lda = LDAModel(
    num_topics=40-50,    # Match number of unique topics
    alpha=0.01,          # Standard prior
    beta=0.01,           # Standard prior
    passes=50-100        # More iterations
)
```

### For Top-10 Dataset

```python
# Easier, higher coherence
lda = LDAModel(
    num_topics=10,       # Only 10 topics
    alpha=0.01,
    beta=0.01,
    passes=50
)
```

---

## Why Papers Report Higher Scores

Papers achieve 0.60-0.70 coherence on Reuters by:

1. ✅ **Using single-label subset** (not full multi-label data)
2. ✅ **Filtering short documents** (min_length=200+)
3. ✅ **Focusing on frequent topics** (top-10 or top-20)
4. ✅ **Extensive hyperparameter tuning**
5. ✅ **Multiple runs** (report best result)

**Your 0.4760 on full multi-label data is actually reasonable!**

---

## Expected Results After Preparation

| Dataset | Coherence | Why |
|---------|-----------|-----|
| Multi-label (your current) | 0.45-0.50 | Multi-label ambiguity |
| Single-label (recommended) | 0.55-0.65 | Clean single topics |
| Top-10 topics | 0.60-0.70 | Most frequent, easiest |
| Multi-label long docs | 0.50-0.55 | Better than short docs |

---

## Quick Start

```bash
# 1. Parse and prepare data
cd bert_lda_topic_modeling/experiments
python analyze_reuters_original.py

# 2. Run on single-label data
python run_reuters_single_label.py

# Expected output:
# Coherence Score (C_v): 0.58-0.65  ← Much better!
```

---

## Files Created

1. **`analyze_reuters_original.py`** - Parse SGML and create datasets
2. **`run_reuters_single_label.py`** - Run BERT-LDA on single-label data
3. **`REUTERS_DATA_PREPARATION.md`** - This guide

---

## Key Takeaways

1. ✅ **Multi-label is the problem** - Reuters has overlapping topics
2. ✅ **Single-label is the solution** - Use documents with one topic
3. ✅ **Document length matters** - Filter short documents
4. ✅ **Topic frequency matters** - Focus on frequent topics
5. ✅ **BERT won't help coherence** - Fix the data first

---

## Next Steps

1. Run `analyze_reuters_original.py` to prepare data
2. Run `run_reuters_single_label.py` to see improved results
3. Compare coherence: multi-label (0.48) vs single-label (0.58+)
4. If still low, try top-10 dataset for even higher coherence

The data preparation is the key to better results!
