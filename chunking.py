from langchain.text_splitter import RecursiveCharacterTextSplitter
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

def chunk_documents(documents: list) -> list:
    """Split documents into semantically meaningful chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True
    )
    try:
        chunks = splitter.split_documents(documents)
        logger.info(f"Split {len(documents)} docs into {len(chunks)} chunks")
        return chunks
    except Exception as e:
        logger.error(f"Chunking failed: {str(e)}")
        raise