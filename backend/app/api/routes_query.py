import logging
import time
import uuid

from fastapi import APIRouter, HTTPException

from backend.app.schemas.api import QueryRequest, QueryResponse, SourceItem
from backend.app.services.generation import generate_answer
from backend.app.services.index_manager import get_active_store
from backend.app.strategies.confidence_aware import confidence_aware_retrieve
from backend.app.strategies.threshold import threshold_retrieve
from backend.app.strategies.traditional import traditional_retrieve


logger = logging.getLogger(__name__)
router = APIRouter(tags=["Query"])


def _format_sources(results: list[dict]) -> list[SourceItem]:
    sources: list[SourceItem] = []
    for index, item in enumerate(results, start=1):
        metadata = item.get("metadata", {}) or {}
        sources.append(
            SourceItem(
                source_id=index,
                document_id=metadata.get("document_id"),
                filename=metadata.get("document_name"),
                page_number=metadata.get("page_number"),
                chunk_id=metadata.get("chunk_id") or metadata.get("evidence_id"),
                score=item.get("score"),
                passage=metadata.get("text", ""),
            )
        )
    return sources


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    if request.strategy == "confidence_aware" and request.max_top_k < request.top_k:
        raise HTTPException(
            status_code=400,
            detail="max_top_k must be greater than or equal to top_k.",
        )

    store = get_active_store()
    query_id = uuid.uuid4().hex
    total_start = time.perf_counter()

    try:
        retrieval_start = time.perf_counter()
        if request.strategy == "traditional":
            retrieval_result = traditional_retrieve(
                query=question,
                store=store,
                top_k=request.top_k,
            )
        elif request.strategy == "threshold":
            retrieval_result = threshold_retrieve(
                query=question,
                store=store,
                top_k=request.top_k,
                similarity_threshold=request.similarity_threshold,
            )
        else:
            facets = (
                [f.strip() for f in request.required_facets if f.strip()]
                if request.required_facets
                else [question]
            )
            if not facets:
                facets = [question]
            retrieval_result = confidence_aware_retrieve(
                query=question,
                store=store,
                required_facets=facets,
                initial_top_k=request.top_k,
                max_top_k=request.max_top_k,
                confidence_threshold=request.confidence_threshold,
                query_variants=request.query_variants,
            )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000.0
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Retrieval failed for query %s", query_id)
        raise HTTPException(
            status_code=500,
            detail="Retrieval failed due to an internal error.",
        ) from exc

    retrieved_items = retrieval_result.get("results", [])
    abstained = bool(retrieval_result.get("abstained", len(retrieved_items) == 0))
    evidence_status = retrieval_result.get(
        "evidence_status",
        "insufficient" if abstained else "sufficient",
    )
    decision_reason = retrieval_result.get("decision_reason")
    confidence = retrieval_result.get("confidence")
    retrieval_info = retrieval_result.get("retrieval_info", {})
    retrieval_rounds = int(
        retrieval_result.get(
            "retrieval_rounds",
            retrieval_info.get("retrieval_rounds", 1),
        )
    )

    generation_ms = 0.0
    citations = None

    if abstained:
        answer = "I cannot answer reliably from the available evidence."
        sources = _format_sources(retrieved_items)
    else:
        try:
            gen_start = time.perf_counter()
            gen_result = generate_answer(question, retrieved_items)
            generation_ms = (time.perf_counter() - gen_start) * 1000.0
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Generation failed for query %s", query_id)
            raise HTTPException(
                status_code=500,
                detail="Answer generation failed due to an internal error.",
            ) from exc

        answer = gen_result.get("answer", "")
        abstained = bool(gen_result.get("abstained", False))
        if abstained:
            evidence_status = "insufficient"
        sources = _format_sources(retrieved_items)
        citations = {
            "cited_source_ids": gen_result.get("cited_source_ids", []),
            "invalid_citations": gen_result.get("invalid_citations", []),
            "citations_valid": gen_result.get("citations_valid", True),
        }

    total_ms = (time.perf_counter() - total_start) * 1000.0

    return QueryResponse(
        query_id=query_id,
        strategy=request.strategy,
        answer=answer,
        abstained=abstained,
        evidence_status=evidence_status,
        decision_reason=decision_reason,
        confidence=confidence,
        sources=sources,
        citations=citations,
        retrieval_rounds=retrieval_rounds,
        timings_ms={
            "retrieval": round(retrieval_ms, 2),
            "generation": round(generation_ms, 2),
            "total": round(total_ms, 2),
        },
        debug=retrieval_info if request.include_debug else None,
    )
