from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from config.settings import settings
import logging
from typing import List

logger = logging.getLogger(__name__)

class FAISSManager:
    def __init__(self):
        self.encoder = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.index = None

    def create_index(self, documents: List[Document]) -> None:
        """Create FAISS index from LangChain Documents"""
        if not documents:
            raise ValueError("No documents provided for index creation")
            
        try:
            # Extract texts and generate embeddings
            texts = [doc.page_content for doc in documents]
            embeddings = self.encoder.encode(texts)
            
            # Create FAISS index with safety parameters
            self.index = FAISS.from_embeddings(
                text_embeddings=list(zip(texts, embeddings)),
                embedding=self.encoder.encode,
                normalize_L2=True,  # Safety normalization
                safe_serialization=True  # Safer serialization format
            )
            logger.info(f"Created FAISS index with {len(documents)} documents")

        except Exception as e:
            logger.error(f"Index creation failed: {str(e)}")
            raise

    def load_existing_index(self, path: str) -> None:
        """Load a pre-built FAISS index safely"""
        try:
            self.index = FAISS.load_local(
                folder_path=path,
                embeddings=self.encoder.encode,
                allow_dangerous_deserialization=settings.FAISS_ALLOW_DESERIALIZATION
            )
            logger.info(f"Loaded FAISS index from {path}")
        except Exception as e:
            logger.error(f"Failed to load index: {str(e)}")
            raise

    def save_index(self, path: str) -> None:
        """Persist FAISS index to disk"""
        if not self.index:
            raise RuntimeError("Index not initialized - create index first")
            
        try:
            self.index.save_local(
                folder_path=path,
                safe_serialization=True  # Maintain safe serialization
            )
            logger.info(f"Saved FAISS index to {path}")
        except Exception as e:
            logger.error(f"Failed to save index: {str(e)}")
            raise