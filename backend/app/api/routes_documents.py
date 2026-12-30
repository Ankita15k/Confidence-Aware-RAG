import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.core.config import (
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_SIZE,
    UPLOAD_DIR,
    ensure_upload_directory,
)
from backend.app.services.pipeline import process_document
from backend.app.services.database import (
    save_document,
    get_document,
    get_document_chunks,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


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
