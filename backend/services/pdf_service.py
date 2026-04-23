import io
import re
from pathlib import Path

import pdfplumber
from fastapi import HTTPException, UploadFile


ALLOWED_EXTENSIONS = {".pdf", ".txt"}


async def extract_text_from_file(file: UploadFile) -> str:
    """Extract text content from PDF or plain text files."""
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are supported.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if extension == ".txt":
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1", errors="ignore")
    else:
        text = extract_text_from_pdf(file_bytes)

    if not text.strip():
        raise HTTPException(status_code=400, detail="No readable text found in file.")

    return text


def extract_text_from_pdf(file) -> str:
    """Extract full text from all PDF pages using pdfplumber, then fallback to PyMuPDF."""
    file_bytes = file if isinstance(file, (bytes, bytearray)) else bytes(file)

    text = ""

    try:
        pages = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                page_text = _clean_text(page_text)
                if page_text:
                    pages.append(page_text)
        text = "\n\n".join(pages)
        if text.strip():
            print(f"[INFO] Extracted text length: {len(text)}")
            return text
    except Exception as exc:
        print(f"[ERROR] pdfplumber extraction failed: {exc}")

    try:
        import fitz  # type: ignore

        pages = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                page_text = page.get_text("text") or ""
                page_text = _clean_text(page_text)
                if page_text:
                    pages.append(page_text)
        text = "\n\n".join(pages)
        print(f"[INFO] Extracted text length: {len(text)}")
        return text
    except Exception as exc:
        print(f"[ERROR] PyMuPDF fallback failed: {exc}")
        return ""


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
