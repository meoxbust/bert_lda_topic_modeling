"""Compare Reuters and 20 Newsgroups using Cluster-Wise Coherence

This script runs both datasets with the same methodology to compare:
1. Which dataset is better for topic modeling?
2. How does document length affect coherence?
3. How does multi-label vs single-label affect results?
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing.preprocessor import TextPreprocessor
from src.feature_extraction.tfidf import TFIDFExtractor
from src.feature_extraction.lda import LDAModel
from src.feature_extraction.bert_embeddings import BERTEmbedder
f