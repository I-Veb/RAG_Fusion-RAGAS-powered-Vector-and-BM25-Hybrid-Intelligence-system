from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import logging
from typing import List

logger = logging.getLogger(__name__)

def load_and_chunk(pdf_path: str) -> List[Document]:
    """Load PDF and split into LangChain Document chunks"""
    try:
        # Load PDF text with page numbers
        reader = PdfReader(pdf_path)
        documents = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text.strip():  # Skip empty pages
                documents.append(Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path,
                        "page": page_num
                    }
                ))

        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )
        
        return splitter.split_documents(documents)
        
    except Exception as e:
        logger.error(f"Failed to process {pdf_path}: {str(e)}")
        raise