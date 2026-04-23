from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi import HTTPException

from services.pdf_service import extract_text_from_file
from services.rag_service import rag_store

router = APIRouter()


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Upload and process a document, then store extracted text in memory."""
    try:
        text = await extract_text_from_file(file)
        rag_store.set_document(text)
        print(f"[INFO] File uploaded: {file.filename} | chars={len(text)} | chunks={len(rag_store.chunks)}")

        return {
            "message": "Document uploaded and processed successfully.",
            "filename": file.filename,
            "characters_extracted": len(text),
            "chunks_created": len(rag_store.chunks),
        }
    except HTTPException as exc:
        print(f"[ERROR] Upload failed: {exc.detail}")
        return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})
    except Exception as exc:
        print(f"[ERROR] Upload failed unexpectedly: {exc}")
        return JSONResponse(status_code=500, content={"error": "Failed to upload and process document."})
