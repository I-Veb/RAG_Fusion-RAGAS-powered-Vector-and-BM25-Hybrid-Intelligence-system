from pathlib import Path
from typing import List
from langchain_core.documents import Document
from .document_loader import load_and_chunk
from infrastructure.vector_db.faiss_manager import FAISSManager
from config.settings import settings
import logging
import pickle

logger = logging.getLogger(__name__)

def process_directory(source_dir: str, verbose: bool = True) -> List[Document]:
    """End-to-end document processing pipeline"""
    all_documents = []
    
    try:
        source_path = Path(source_dir)
        if not source_path.exists():
            raise FileNotFoundError(f"Directory {source_dir} not found")

        if verbose:
            print(f"\n🔍 Processing directory: {source_path.resolve()}")

        # Process PDF files
        pdf_files = list(source_path.glob("*.pdf"))
        if not pdf_files:
            raise ValueError("No PDF files found in directory")

        for pdf_file in pdf_files:
            try:
                if verbose:
                    print(f"\n📄 Processing: {pdf_file.name}")
                
                documents = load_and_chunk(str(pdf_file))
                all_documents.extend(documents)
                
                if verbose:
                    print(f"  ✅ Created {len(documents)} document chunks")

            except Exception as e:
                logger.error(f"Skipped {pdf_file}: {str(e)}")
                if verbose:
                    print(f"  ⚠️  Skipped {pdf_file.name}: {str(e)}")
                continue

        # Create and save index
        faiss_manager = FAISSManager()
        faiss_manager.create_index(all_documents)
        
        index_path = Path(settings.FAISS_INDEX_PATH)
        index_path.mkdir(parents=True, exist_ok=True)
        faiss_manager.save_index(str(index_path))
        
        # Save document metadata
        with open(index_path / "documents.pkl", "wb") as f:
            pickle.dump([doc.dict() for doc in all_documents], f)

        if verbose:
            print(f"\n✅ Successfully processed {len(all_documents)} document chunks")
            print(f"Index saved to: {index_path.resolve()}")

        return all_documents

    except Exception as e:
        logger.critical(f"Pipeline failed: {str(e)}")
        if verbose:
            print(f"\n❌ Critical error: {str(e)}")
        raise