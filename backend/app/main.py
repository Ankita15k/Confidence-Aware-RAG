from fastapi import FastAPI

from backend.app.api.routes_documents import router as documents_router


app = FastAPI(
    title="Confidence-Aware RAG API",
    description="Document ingestion and confidence-aware retrieval system.",
    version="1.0.0",
)


@app.get("/")
async def root():
    return {
        "message": "Confidence-Aware RAG API is running",
        "status": "healthy",
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


app.include_router(documents_router)
