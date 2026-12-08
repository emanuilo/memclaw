"""Extract text from PDFs received in chat.

Platforms download the file; this module turns the bytes into text (or a
clear error) so the shared inbound pipeline can build a prompt the same way
it does for a voice transcription.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

from loguru import logger
from pypdf import PdfReader
from pypdf.errors import PdfReadError

# Big enough for typical personal docs; small enough to parse safely in-process.
# Telegram's getFile limit is 20 MB, so this also keeps us under that.
MAX_PDF_BYTES = 10 * 1024 * 1024
# Cap how much extracted text goes in the agent prompt (about 5k tokens), so
# one long PDF doesn't fill the conversation; the prompt says when it was cut.
MAX_PDF_CHARS = 20_000

PDF_TOO_LARGE = (
    f"That PDF is too large for me to read (max {MAX_PDF_BYTES // (1024 * 1024)} MB). "
    "Try a smaller file or split it into parts."
)
PDF_ENCRYPTED = (
    "That PDF is password-protected, so I can't read it. "
    "Send an unlocked copy if you want me to remember it."
)
PDF_NO_TEXT = (
    "I couldn't find any extractable text in that PDF "
    "(it may be scanned images only). "
    "Try sending photos of the pages, or a text-based PDF."
)
PDF_CORRUPT = (
    "That file doesn't look like a readable PDF. "
    "It may be corrupted — try exporting or re-saving it and send it again."
)
PDF_KEPT = "I kept the file, so you can ask me to send it back."

# How much of the extracted text is embedded so the file can be found again.
# The chat prompt can carry more (MAX_PDF_CHARS); embeddings have a tighter limit.
INDEX_DESCRIPTION_CHARS = 8_000


@dataclass(frozen=True)
class PdfText:
    """Extracted PDF text, or a user-facing *error* if extraction failed."""

    text: str = ""
    error: str | None = None
    truncated: bool = False


def is_hard_reject(error: str | None) -> bool:
    """Oversized and corrupt files are not stored. Encrypted and image-only
    PDFs are real files the user can ask to get back, so they are kept."""
    return error in (PDF_TOO_LARGE, PDF_CORRUPT)


def registry_description(filename: str, text: str, caption: str, error: str | None) -> str:
    """Text stored with the file so a later search can find it. The file
    name and caption come first: they are what the user will ask for it by."""
    lines = [f"PDF: {filename}"]
    if caption:
        lines.append(f"Caption: {caption}")
    if error == PDF_ENCRYPTED:
        lines.append("Password-protected, no text")
    elif error == PDF_NO_TEXT:
        lines.append("No extractable text")
    else:
        lines.append(text[:INDEX_DESCRIPTION_CHARS])
    return "\n".join(lines)


def unreadable_note(error: str) -> str:
    """What the agent is told in place of the text of a kept PDF it can't
    read, so it can still act on the caption and tell the user why."""
    reason = (
        "it is password-protected" if error == PDF_ENCRYPTED
        else "it has no text layer (it may be scanned images only)"
    )
    return (
        f"(The text of this PDF can't be read: {reason}. "
        "Only the caption is known. Tell the user the text couldn't be read.)"
    )


def extract_pdf_text(data: bytes) -> PdfText:
    """Text from a PDF's bytes, or a PdfText whose *error* explains why not.

    Oversized, encrypted, empty (image-only / no text) and corrupt files are
    reported as errors; nothing here raises to the caller.
    """
    if len(data) > MAX_PDF_BYTES:
        return PdfText(error=PDF_TOO_LARGE)
    if not data:
        return PdfText(error=PDF_CORRUPT)

    text, error = _read_pages(data)
    if error:
        return PdfText(error=error)
    if not text:
        return PdfText(error=PDF_NO_TEXT)
    if len(text) > MAX_PDF_CHARS:
        return PdfText(text=text[:MAX_PDF_CHARS], truncated=True)
    return PdfText(text=text)


def _read_pages(data: bytes) -> tuple[str, str | None]:
    """`(text, None)` on success, or `("", error message)` on failure."""
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not _unlock(reader):
            return "", PDF_ENCRYPTED
        return _page_text(reader), None
    except PdfReadError as exc:
        logger.warning("PDF parse failed: {exc}", exc=exc)
        return "", PDF_CORRUPT
    except Exception as exc:
        logger.exception("Unexpected PDF extraction failure: {exc}", exc=exc)
        return "", PDF_CORRUPT


def _unlock(reader: PdfReader) -> bool:
    """True if the PDF opened with an empty password (common for 'restricted' files)."""
    try:
        return bool(reader.decrypt(""))
    except Exception as exc:
        logger.exception("PDF decrypt failed: {exc}", exc=exc)
        return False


def _page_text(reader: PdfReader) -> str:
    """The text of every page that can be read. A page whose text can't be
    extracted (a broken font, say) is skipped, not the whole file."""
    parts: list[str] = []
    for number, page in enumerate(reader.pages, 1):
        try:
            parts.append(page.extract_text() or "")
        except Exception as exc:
            logger.exception("PDF page {n} text extraction failed: {exc}", n=number, exc=exc)
    return "\n".join(parts).strip()
