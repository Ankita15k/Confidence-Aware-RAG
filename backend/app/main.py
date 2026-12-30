from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.services.database import initialize_database
from backend.app.api.routes_documents import router as documents_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(
    title="Confidence-Aware RAG API",
    description="Backend API for Confidence-Aware Retrieval-Augmented Generation.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def root():
    return {"message": "Confidence-Aware RAG API is running."}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


app.include_router(documents_router)