from fastapi import APIRouter
from fastapi.responses import JSONResponse

from models.request_models import QuestionRequest
from services.ai_service import generate_response
from services.rag_service import rag_store

router = APIRouter()


@router.post("/ask")
def ask_question(payload: QuestionRequest) -> dict:
    """Answer a question using relevant chunks from the uploaded document."""
    try:
        question = (payload.question or "").strip()
        if not question:
            return JSONResponse(status_code=400, content={"error": "Question cannot be empty."})

        if not rag_store.has_document():
            return JSONResponse(
                status_code=400,
                content={"error": "No document uploaded"},
            )

        context = rag_store.get_document().strip()
        if not context:
            return JSONResponse(status_code=400, content={"error": "No document uploaded"})

        chunks = rag_store.retrieve_relevant_chunks(question, top_k=3)
        if chunks:
            context = "\n\n".join(chunks)

        prompt = (
            "You are a document question-answering assistant. "
            "Use only the provided context to answer. "
            "If the answer is not present in the context, say that clearly.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer clearly."
        )

        answer = generate_response(prompt)
        print(f"[INFO] Question asked: {question}")
        return {"answer": answer}
    except Exception as exc:
        print(f"[ERROR] Q&A failed unexpectedly: {exc}")
        return JSONResponse(status_code=500, content={"error": "Failed to answer question."})
