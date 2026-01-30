from sklearn.feature_extraction.text import TfidfVectorizer
from gensim import corpora
from gensim.models import TfidfModel
import numpy as np

class TFIDFExtractor:
    def __init__(self, max_features=5000, min_df=2, max_df=0.95):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.vectorizer = None
        self.dictionary = None
        self.tfidf_model = None
        
    def fit_transform(self, tokenized_docs):
        """
        Args:
            tokenized_docs: List[List[str]] - tokenized documents
            
        Returns:
            tfidf_corpus: Gensim TF-IDF corpus for LDA
            bow_corpus: Gensim BOW corpus for LDA  
            dictionary: Gensim dictionary
            filtered_docs: List[str] - TF-IDF filtered documents for BERT
        """
        # Create gensim dictionary and corpus for LDA
        self.dictionary = corpora.Dictionary(tokenized_docs)
        
        # Filter extremes (remove very rare and very common words)
        self.dictionary.filter_extremes(
            no_below=self.min_df,
            no_above=self.max_df,
            keep_n=self.max_features
        )
        
        bow_corpus = [self.dictionary.doc2bow(doc) for doc in tokenized_docs]
        
        # Create TF-IDF model
        self.tfidf_model = TfidfModel(bow_corpus)
        tfidf_corpus = self.tfidf_model[bow_corpus]
        
        # Create filtered documents for BERT (only keep TF-IDF selected words)
        filtered_docs = []
        for doc_tokens in tokenized_docs:
            # Keep only words that are in the dictionary (survived TF-IDF filtering)
            filtered_tokens = [token for token in doc_tokens if token in self.dictionary.token2id]
            filtered_docs.append(' '.join(filtered_tokens))
        
        return tfidf_corpus, bow_corpus, self.dictionary, filtered_docs
    
    def get_feature_names(self):
        if self.dictionary:
            return list(self.dictionary.token2id.keys())
        return [] 