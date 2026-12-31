from typing import Any, Literal

from pydantic import BaseModel, Field


StrategyName = Literal["traditional", "threshold", "confidence_aware"]


class IndexRequest(BaseModel):
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional subset of document IDs to index. Indexes all documents if omitted.",
    )
    index_name: str = Field(default="rag_index", min_length=1, max_length=64)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    strategy: StrategyName = "confidence_aware"
    top_k: int = Field(default=5, ge=1, le=50)
    max_top_k: int = Field(default=20, ge=1, le=100)
    similarity_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    required_facets: list[str] | None = None
    query_variants: list[str] | None = None
    include_debug: bool = False


class ExperimentRunRequest(BaseModel):
    experiment_name: str = Field(default="evaluation_run", min_length=1, max_length=100)
    limit: int = Field(default=10, ge=1, le=5000)
    include_unanswerable: bool = True
    enable_generation: bool = False
    dataset_path: str | None = None
    config_path: str | None = None


class SourceItem(BaseModel):
    source_id: int
    document_id: str | None = None
    filename: str | None = None
    page_number: int | None = None
    chunk_id: str | None = None
    score: float | None = None
    passage: str


class QueryResponse(BaseModel):
    query_id: str
    strategy: StrategyName
    answer: str
    abstained: bool
    evidence_status: Literal["sufficient", "insufficient"]
    decision_reason: str | None = None
    confidence: dict[str, Any] | None = None
    sources: list[SourceItem] = Field(default_factory=list)
    citations: dict[str, Any] | None = None
    retrieval_rounds: int = 1
    timings_ms: dict[str, float] = Field(default_factory=dict)
    debug: dict[str, Any] | None = None
