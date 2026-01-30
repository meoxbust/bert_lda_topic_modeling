import pandas as pd
import numpy as np
from pathlib import Path

class ReutersLoader:
    def __init__(self, data_dir="data/Reuters-21578", split_type="ModApte"):
        """
        Load Reuters-21578 dataset
        
        Args:
            data_dir: Path to Reuters data directory
            split_type: One of "ModApte", "ModLewis", "ModHayes"
        """
        self.data_dir = Path(data_dir)
        self.split_type = split_type
        
    def load_data(self, subset="train", min_doc_length=50):
        """
        Load Reuters documents
        
        Args:
            subset: "train", "test", or "unused"
            min_doc_length: Minimum document length in characters
            
        Returns:
            documents: List of document texts
            topics: List of topic labels (multi-label)
            metadata: DataFrame with additional info
        """
        file_path = self.data_dir / f"{self.split_type}_{subset}.csv"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Reuters file not found: {file_path}")
        
        print(f"Loading Reuters-21578 {self.split_type} {subset} split...")
        df = pd.read_csv(file_path)
        
        # Filter out documents that are too short
        df = df[df['text'].str.len() >= min_doc_length]
        
        # Clean and extract data
        documents = df['text'].fillna('').tolist()
        topics = df['topics'].fillna('').tolist()
        
        # Parse topics (they're comma-separated)
        parsed_topics = []
        for topic_str in topics:
            if pd.isna(topic_str) or topic_str == '':
                parsed_topics.append([])
            else:
                parsed_topics.append([t.strip() for t in topic_str.split(',')])
        
        print(f"Loaded {len(documents)} documents")
        print(f"Average document length: {np.mean([len(doc) for doc in documents]):.0f} characters")
        
        # Get topic statistics
        all_topics = set()
        for topic_list in parsed_topics:
            all_topics.update(topic_list)
        all_topics.discard('')  # Remove empty topics
        
        print(f"Number of unique topics: {len(all_topics)}")
        print(f"Most common topics: {self._get_top_topics(parsed_topics, top_k=10)}")
        
        return documents, parsed_topics, df
    
    def _get_top_topics(self, parsed_topics, top_k=10):
        """Get most frequent topics"""
        topic_counts = {}
        for topic_list in parsed_topics:
            for topic in topic_list:
                if topic and topic != '':
                    topic_counts[topic] = topic_counts.get(topic, 0) + 1
        
        sorted_topics = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)
        return sorted_topics[:top_k]
    
    def get_single_label_data(self, subset="train", min_doc_length=50, min_topic_freq=50):
        """
        Get single-label version of Reuters data (documents with exactly one topic)
        
        Args:
            subset: "train", "test", or "unused"
            min_doc_length: Minimum document length
            min_topic_freq: Minimum frequency for a topic to be included
            
        Returns:
            documents: List of document texts
            labels: List of single topic labels
            label_names: List of unique label names
        """
        documents, topics, df = self.load_data(subset, min_doc_length)
        
        # Filter to single-topic documents
        single_topic_docs = []
        single_topic_labels = []
        
        for doc, topic_list in zip(documents, topics):
            if len(topic_list) == 1 and topic_list[0] != '':
                single_topic_docs.append(doc)
                single_topic_labels.append(topic_list[0])
        
        # Count topic frequencies
        topic_counts = {}
        for topic in single_topic_labels:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
        
        # Filter by minimum frequency
        frequent_topics = {topic for topic, count in topic_counts.items() 
                          if count >= min_topic_freq}
        
        # Keep only documents with frequent topics
        filtered_docs = []
        filtered_labels = []
        
        for doc, topic in zip(single_topic_docs, single_topic_labels):
            if topic in frequent_topics:
                filtered_docs.append(doc)
                filtered_labels.append(topic)
        
        # Create label mapping
        unique_labels = sorted(list(frequent_topics))
        label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
        label_ids = [label_to_id[label] for label in filtered_labels]
        
        print(f"Single-label dataset: {len(filtered_docs)} documents")
        print(f"Number of classes: {len(unique_labels)}")
        print(f"Classes: {unique_labels}")
        
        return filtered_docs, label_ids, unique_labels