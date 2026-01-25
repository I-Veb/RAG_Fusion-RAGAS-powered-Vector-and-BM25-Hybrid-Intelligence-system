from fastapi import FastAPI
from config.settings import settings
from api.endpoints import rag

app = FastAPI(
    title="Advanced RAG API",
    version="1.0.0",
    description="Production-grade RAG system with hybrid retrieval"
)

app.include_router(rag.router, prefix="/api/v1", tags=["RAG"])

@app.on_event("startup")
async def startup():
    from config import logging_config

    logging_config.setup_logging()

#test comment
