from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


class ExtractionError(ValueError):
    """The uploaded file cannot be turned into text."""


def extract_text(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise ExtractionError("Only .pdf and .txt files are supported.")
    try:
        if suffix == ".txt":
            text = data.decode("utf-8-sig")
        else:
            reader = PdfReader(BytesIO(data))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise ExtractionError(f"Could not read the {suffix} file.") from exc
    if not text.strip():
        raise ExtractionError("No text found (scanned PDFs need OCR).")
    return text.strip()
