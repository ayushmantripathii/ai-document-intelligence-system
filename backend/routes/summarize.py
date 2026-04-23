from fastapi import APIRouter
from fastapi.responses import JSONResponse

from services.ai_service import generate_response
from services.rag_service import rag_store

router = APIRouter()


@router.post("/summarize")
def summarize_document() -> dict:
    """Generate a summary for the currently uploaded document."""
    try:
        if not rag_store.has_document():
            return JSONResponse(
                status_code=400,
                content={"error": "No document uploaded. Please upload a file first."},
            )

        document_text = rag_store.get_document().strip()
        if not document_text:
            return JSONResponse(status_code=400, content={"error": "Uploaded document is empty."})

        prompt = (
            "Summarize the following document in clear bullet points and include key insights.\n\n"
            f"Document:\n{document_text[:12000]}"
        )

        summary = generate_response(prompt)
        print("[INFO] Summary generated successfully.")
        return {"summary": summary}
    except Exception as exc:
        print(f"[ERROR] Summarization failed unexpectedly: {exc}")
        return JSONResponse(status_code=500, content={"error": "Failed to summarize document."})
