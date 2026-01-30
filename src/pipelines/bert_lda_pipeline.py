from src.fusion.feature_fusion import FeatureFusion

class BertLDAPipeline:
    def __init__(self, preprocessor, tfidf, lda, bert, umap, clusterer):
        self.preprocessor = preprocessor
        self.tfidf = tfidf
        self.lda = lda
        self.bert = bert
        self.umap = umap
        self.clusterer = clusterer
    
    def run(self, documents):
        # Step 1: Preprocess documents
        docs_clean = self.preprocessor.preprocess(documents)
        tokenized_docs = [doc.split() for doc in docs_clean]
        
        # Step 2: Apply TF-IDF filtering
        print("Applying TF-IDF filtering...")
        tfidf_corpus, bow_corpus, dictionary, filtered_docs = self.tfidf.fit_transform(tokenized_docs)
        print(f"TF-IDF vocabulary size: {len(dictionary)}")
        
        # Step 3: Train LDA on TF-IDF corpus
        print("Training LDA model...")
        self.lda.fit(tfidf_corpus, dictionary)
        lda_features = self.lda.document_topic_matrix(bow_corpus)
        
        # Step 4: Generate BERT embeddings from TF-IDF filtered documents
        print("Generating BERT embeddings from TF-IDF filtered documents...")
        bert_embeddings = self.bert.encode(filtered_docs)  # Use filtered docs, not clean docs
        
        # Step 5: Fuse features
        print("Fusing LDA and BERT features...")
        fusion = FeatureFusion(method="concatenate", normalize=True)
        fused = fusion.fuse(lda_features, bert_embeddings)
        
        # Step 6: Dimensionality reduction
        print("Applying UMAP dimensionality reduction...")
        reduced = self.umap.fit_transform(fused)
        
        # Step 7: Clustering
        print("Performing clustering...")
        clusters = self.clusterer.fit_predict(reduced)
        
        return {
            "clusters": clusters,
            "reduced_embeddings": reduced,
            "topics": self.lda.get_topics(),
            "dictionary": dictionary,
            "clean_docs": docs_clean,
            "filtered_docs": filtered_docs,  # Include filtered docs for analysis
            "lda_features": lda_features,
            "bert_embeddings": bert_embeddings,
            "fused_features": fused
        }