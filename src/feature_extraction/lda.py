# from gensim import corpora
from gensim.models import LdaModel
import numpy as np

class LDAModel:
    def __init__(self, num_topics, alpha, beta, passes):
        self.num_topics = num_topics
        self.alpha = alpha
        self.beta = beta
        self.passes = passes
        
    def fit(self, tfidf_corpus, dictionary):
        self.dictionary = dictionary
        self.model = LdaModel(
            corpus=tfidf_corpus,
            id2word=dictionary,
            num_topics=self.num_topics,
            alpha=self.alpha,
            eta=self.beta,
            passes=self.passes,
            random_state=42
        )
        
    def document_topic_matrix(self, corpus):
        doc_topics = []
        for doc in corpus:
            topic_dist = [0.0] * self.num_topics
            for topic_id, prob in self.model.get_document_topics(doc):
                topic_dist[topic_id] = prob
            doc_topics.append(topic_dist)
        return np.array(doc_topics)

    def get_topics(self, topn=10):
        return [
            [word for word, _ in self.model.show_topic(i, topn=topn)]
            for i in range(self.num_topics)
        ]