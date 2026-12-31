import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.core.config import (
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_SIZE,
    UPLOAD_DIR,
    ensure_upload_directory,
)
from backend.app.schemas.api import IndexRequest
from backend.app.services.database import (
    delete_document as db_delete_document,
    get_document,
    get_document_chunks,
    list_documents as db_list_documents,
    save_document,
)
from backend.app.services.index_manager import rebuild_index_from_db
from backend.app.services.pipeline import process_document

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get("")
@router.get("/")
async def list_documents():
    documents = db_list_documents()
    return {
        "documents": documents,
        "count": len(documents),
    }


@router.post("/index")
async def index_documents(request: IndexRequest | None = None):
    payload = request or IndexRequest()
    try:
        summary = rebuild_index_from_db(
            document_ids=payload.document_ids,
            index_name=payload.index_name,
            persist=True,
        )
        return {
            "status": "indexed",
            **summary,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Indexing failed: {str(exc)}",
        ) from exc


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported.",
        )

    ensure_upload_directory()

    document_id = uuid.uuid4().hex
    safe_filename = f"{document_id}{extension}"
    file_path = UPLOAD_DIR / safe_filename

    try:
        content = await file.read(MAX_UPLOAD_SIZE + 1)

        if len(content) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File exceeds the 10 MB upload limit.",
            )

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        file_path.write_bytes(content)

        result = process_document(file_path)

        save_document(
            document_id=document_id,
            original_filename=filename,
            stored_filename=safe_filename,
            file_type=result["document"]["file_type"],
            page_count=result["document"]["page_count"],
            chunks=result["chunks"],
        )

        result["document"]["document_id"] = document_id
        result["document"]["original_filename"] = filename

        return result

    except HTTPException:
        raise

    except Exception as exc: 
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()
@router.get("/{document_id}")
async def retrieve_document(document_id: str):
    document = get_document(document_id)

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    chunks = get_document_chunks(document_id)

    return {
        "document": document,
        "chunks": chunks,
    }


@router.delete("/{document_id}")
async def delete_document(document_id: str):
    document = get_document(document_id)

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    stored_filename = document.get("stored_filename")
    deleted = db_delete_document(document_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    if stored_filename:
        file_path = UPLOAD_DIR / Path(stored_filename).name
        file_path.unlink(missing_ok=True)

    # Rebuild the active FAISS index so deleted chunks cannot remain retrievable.
    index_summary = rebuild_index_from_db(persist=True)

    return {
        "status": "deleted",
        "document_id": document_id,
        "index": index_summary,
    }
