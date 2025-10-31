from sentence_transformers import CrossEncoder
from typing import List, Dict
from config.settings import settings
import numpy as np

class ReRanker:
    def __init__(self):
        self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    
    def rerank(self, query: str, documents: List[Dict]) -> List[Dict]:
        pairs = [(query, doc["content"]) for doc in documents]
        scores = self.model.predict(pairs)
        sorted_indices = np.argsort(scores)[::-1]
        return [documents[i] for i in sorted_indices]