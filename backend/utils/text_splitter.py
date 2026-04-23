from typing import List


def split_text_into_chunks(text: str, chunk_size: int = 400, overlap: int = 60) -> List[str]:
    """Split text into overlapping chunks for retrieval."""
    if not text or not text.strip():
        return []

    if chunk_size < 1:
        chunk_size = 400
    if overlap < 0:
        overlap = 0
    if overlap >= chunk_size:
        overlap = max(chunk_size // 5, 1)

    cleaned_text = " ".join(text.split())
    chunks: List[str] = []
    start = 0
    text_length = len(cleaned_text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = cleaned_text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end == text_length:
            break

        start = max(end - overlap, 0)

    return chunks
