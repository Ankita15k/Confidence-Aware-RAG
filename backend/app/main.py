import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes_documents import router as documents_router
from backend.app.api.routes_experiments import router as experiments_router
from backend.app.api.routes_query import router as query_router
from backend.app.core.logging_config import configure_logging
from backend.app.services.database import initialize_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    initialize_database()
    yield


app = FastAPI(
    title="Confidence-Aware RAG API",
    description="Backend API for Confidence-Aware Retrieval-Augmented Generation.",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "Confidence-Aware RAG API is running."}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.get("/api/health")
async def api_health_check():
    return {"status": "ok"}


# SRS §8.2 REST API routes under /api
app.include_router(documents_router, prefix="/api")
app.include_router(query_router, prefix="/api")
app.include_router(experiments_router, prefix="/api")

# Keep legacy root mount for backward compatibility with existing tests/clients
app.include_router(documents_router)
