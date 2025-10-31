# from langchain_openai import ChatOpenAI
# from langchain.schema import HumanMessage, SystemMessage
# from config.settings import settings
# import logging
# from functools import lru_cache
# from typing import Tuple

# logger = logging.getLogger(__name__)

# class LLMClient:
#     """Production-grade LLM client with caching and retries"""
    
#     def __init__(self):
#         self.llm = ChatOpenAI(
#             model=settings.LLM_MODEL,
#             temperature=0.3,
#             max_retries=3,
#             openai_api_key=settings.OPENAI_API_KEY
#         )
    
#     @lru_cache(maxsize=1000)
#     def generate(self, query: str, context: str) -> Tuple[str, dict]:
#         """Generate response with citations"""
#         try:
#             messages = [
#                 SystemMessage(content="You are a factual assistant. Use only the provided context."),
#                 HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}")
#             ]
            
#             response = self.llm(messages)
#             return response.content, {"model": settings.LLM_MODEL}
            
#         except Exception as e:
#             logger.error(f"Generation failed: {str(e)}")
#             return "I couldn't generate a response. Please try again.", {}

# def generate_response(query: str, context: str) -> str:
#     """Public interface for response generation"""
#     client = LLMClient()
#     response, _ = client.generate(query, context)
#     return response



from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage
from config.settings import settings
import logging
from functools import lru_cache

logger = logging.getLogger(__name__)

class LLMClient:
    """Production-grade LLM client with caching"""
    
    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            temperature=0.3,
            max_retries=3
        )
    
    @lru_cache(maxsize=100)
    def generate(self, query: str, context: str) -> str:
        """Generate response with context"""
        try:
            messages = [
                SystemMessage(content="You are a factual assistant. Use only the context below."),
                HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}")
            ]
            return self.llm.invoke(messages).content
        except Exception as e:
            logger.error(f"Generation failed: {str(e)}")
            return "I couldn't generate a response. Please try again."

def generate_response(query: str, context: str) -> str:
    """Public interface for response generation"""
    return LLMClient().generate(query, context)