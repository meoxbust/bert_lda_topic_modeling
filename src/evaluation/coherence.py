from gensim.models.coherencemodel import CoherenceModel

def compute_coherence(topics, texts, dictionary):
    cm = CoherenceModel(
        topics=topics,
        texts=[t.split() for t in texts],
        dictionary=dictionary,
        coherence="c_v"
    )
    return cm.get_coherence()