import os
import re

from groq import Groq


DEFAULT_MODEL = "llama-3.1-8b-instant"
FALLBACK_ANSWER = "Not found in document."


def generate_response(prompt: str) -> str:
    """Send a prompt to Groq and return the generated text response."""
    try:
        if not prompt or not prompt.strip():
            return FALLBACK_ANSWER

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            print("[ERROR] GROQ_API_KEY is missing. Using fallback response.")
            return FALLBACK_ANSWER

        context, question = _extract_context_and_question(prompt)
        if not context:
            context = prompt.strip()
        if not question:
            question = "Summarize the document."

        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Answer ONLY using the provided context. If answer is not found, say 'Not found in document.'",
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
            temperature=0.2,
        )

        content = completion.choices[0].message.content if completion.choices else None
        if not content:
            print("[ERROR] Empty Groq response. Using fallback response.")
            return FALLBACK_ANSWER

        return content
    except Exception as exc:
        print(f"[ERROR] Groq API call failed: {exc}. Using fallback response.")
        return FALLBACK_ANSWER


def _extract_context_and_question(prompt: str) -> tuple[str, str]:
    context = ""
    question = ""

    context_match = re.search(r"Context:\s*(.*?)\s*Question:\s*", prompt, flags=re.IGNORECASE | re.DOTALL)
    question_match = re.search(r"Question:\s*(.*?)(?:\n\s*Answer|$)", prompt, flags=re.IGNORECASE | re.DOTALL)

    if context_match:
        context = context_match.group(1).strip()
    if question_match:
        question = question_match.group(1).strip()

    return context, question