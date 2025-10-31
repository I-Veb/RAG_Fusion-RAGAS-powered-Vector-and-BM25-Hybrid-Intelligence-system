# from fastapi import APIRouter, HTTPException
# from core.retrieval.hybrid_retriever import HybridRetriever
# from core.generation.llm_client import generate_response
# from api.models.schemas import QueryRequest, Response
# from config.settings import settings
# import logging
# from typing import List

# router = APIRouter()
# logger = logging.getLogger(__name__)

# class HybridRetrieverWrapper(HybridRetriever):
#     """Add explicit retrieve method signature for type checking"""
#     def retrieve(self, query: str, top_k: int) -> List:
#         return super().retrieve(query, top_k)

# def _format_citations(documents: List) -> List[dict]:
#     return [
#         {
#             "page_content": doc.page_content,
#             "page": doc.metadata.get("page", ""),
#             "source": doc.metadata.get("source", "")
#         } for doc in documents
#     ]

# @router.post("/query", response_model=Response)
# async def handle_query(request: QueryRequest):
#     try:
#         # Initialize retriever with explicit type
#         retriever: HybridRetrieverWrapper = HybridRetriever.load_from_index(
#             settings.FAISS_INDEX_PATH
#         )
        
#         # Now PyLint/IDE will recognize .retrieve()
#         contexts = retriever.retrieve(
#             query=request.query,
#             top_k=request.top_k
#         )
        
#         # Rest of the code remains the same...
#         context_str = "\n\n".join([doc.page_content for doc in contexts])
#         answer = generate_response(
#             query=request.query,
#             context=context_str
#         )
        
#         return Response(
#             answer=answer,
#             citations=_format_citations(contexts)
#         )
        
#     except Exception as e:
#         logger.error(f"Error: {str(e)}")
#         raise HTTPException(status_code=500, detail=str(e))


from fastapi import APIRouter, HTTPException
from core.retrieval.hybrid_retriever import HybridRetriever
from core.generation.llm_client import generate_response
from api.models.schemas import QueryRequest, Response
from config.settings import settings
import logging
from langchain.schema import Document
from typing import List

router = APIRouter()
logger = logging.getLogger(__name__)

def format_citations(docs: List[Document]) -> List[dict]:
    return [{
        "text": doc.page_content,
        "page": doc.metadata.get("page", ""),
        "source": doc.metadata.get("source", "")
    } for doc in docs]

@router.post("/query", response_model=Response)
async def handle_query(request: QueryRequest):
    try:
        # Initialize retriever
        retriever = HybridRetriever.load_from_index(settings.FAISS_INDEX_PATH)
        
        # Retrieve contexts
        contexts = retriever.retrieve(request.query, request.top_k)
        
        # Generate response
        context_str = "\n".join([doc.page_content for doc in contexts])
        answer = generate_response(request.query, context_str)
        
        return Response(
            answer=answer,
            citations=format_citations(contexts))
            
    except Exception as e:
        logger.error(f"Query failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))