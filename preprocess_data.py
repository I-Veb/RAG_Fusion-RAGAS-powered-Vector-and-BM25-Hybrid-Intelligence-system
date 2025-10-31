from core.ingestion import pipeline

def preprocess(source_dir: str):
    """Clean and normalize raw documents"""
    # Add your PDF preprocessing logic here
    pipeline.ingest_documents(source_dir)