from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain.schema import Document
from typing import List, Type
import numpy as np
import logging
import pickle
import os

logger = logging.getLogger(__name__)

class HybridRetriever:
    """Production-grade hybrid retriever with FAISS + BM25 + re-ranking"""
    
    def __init__(self, 
                 vector_db: FAISS,
                 documents: List[Document],
                 reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.vector_db = vector_db
        self.documents = documents
        self.bm25 = BM25Okapi([doc.page_content for doc in documents])
        self.reranker = CrossEncoder(reranker_model)

    @classmethod
    def load_from_index(cls: Type['HybridRetriever'],
                       index_path: str) -> 'HybridRetriever':
        """Load pre-built index with safety checks"""
        from config.settings import settings
        
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index path {index_path} not found")

        # Load embeddings
        embeddings = HuggingFaceBgeEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True}
        )

        # Load FAISS index
        vector_db = FAISS.load_local(
            folder_path=index_path,
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )

        # Load document metadata
        with open(os.path.join(index_path, "documents.pkl"), "rb") as f:
            documents = pickle.load(f)

        return cls(vector_db, documents)

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        """Hybrid retrieval pipeline"""
        # Vector search
        vector_docs = self.vector_db.similarity_search(query, k=top_k*2)
        
        # BM25 search
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_indices = np.argsort(bm25_scores)[::-1][:top_k*2]
        bm25_docs = [self.documents[i] for i in bm25_indices]
        
        # Fusion and deduplication
        combined = list({doc.page_content: doc for doc in vector_docs + bm25_docs}.values())
        
        # Re-rank
        pairs = [(query, doc.page_content) for doc in combined]
        scores = self.reranker.predict(pairs)
        ranked_indices = np.argsort(scores)[::-1]
        
        return [combined[i] for i in ranked_indices[:top_k]]