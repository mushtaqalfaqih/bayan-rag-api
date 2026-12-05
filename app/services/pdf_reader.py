import io

from pypdf import PdfReader
from pypdf.errors import PyPdfError


def extract_pdf_text(data: bytes) -> str:
    """Return the text of a PDF with pages separated by form feeds."""
    if not data:
        raise ValueError("PDF file is empty")
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except (PyPdfError, ValueError, OSError) as exc:
        raise ValueError("Could not read the PDF file") from exc
    if not any(pages):
        raise ValueError("No extractable text found in the PDF (scanned file?)")
    return "\f".join(pages)
