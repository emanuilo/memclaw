"""PDF text extraction (memclaw.bot.pdf) and the inbound prompt built from it."""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import pytest
from pypdf import PageObject, PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from memclaw.bot.inbound import Inbound
from memclaw.bot.pdf import (
    MAX_PDF_BYTES,
    PDF_CORRUPT,
    PDF_ENCRYPTED,
    PDF_NO_TEXT,
    PDF_TOO_LARGE,
    extract_pdf_text,
    registry_description,
)


def make_text_pdf(text: str) -> bytes:
    """A minimal one-page PDF whose extractable text is *text*."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 12 Tf 50 700 Td ({escaped}) Tj ET".encode()
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    stream = DecodedStreamObject()
    stream.set_data(content)
    page[NameObject("/Contents")] = stream
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def make_blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def make_encrypted_pdf(text: str = "secret", password: str = "secret") -> bytes:
    writer = PdfWriter()
    writer.append(PdfReader(BytesIO(make_text_pdf(text))))
    writer.encrypt(password)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_extracts_text():
    result = extract_pdf_text(make_text_pdf("Policy deductible is 500"))
    assert result.error is None
    assert "Policy deductible is 500" in result.text
    assert result.truncated is False


def test_oversized_file():
    result = extract_pdf_text(b"x" * (MAX_PDF_BYTES + 1))
    assert result.error == PDF_TOO_LARGE
    assert result.text == ""


def test_empty_bytes():
    assert extract_pdf_text(b"").error == PDF_CORRUPT


def test_corrupt_file():
    assert extract_pdf_text(b"%PDF-1.4 not a real pdf").error == PDF_CORRUPT


def test_encrypted_file():
    assert extract_pdf_text(make_encrypted_pdf()).error == PDF_ENCRYPTED


def test_image_only_or_blank_pdf():
    assert extract_pdf_text(make_blank_pdf()).error == PDF_NO_TEXT


def test_a_page_that_fails_is_skipped_not_the_file(monkeypatch):
    """pypdf can raise on one page (a broken font); the other pages still count."""
    writer = PdfWriter()
    for text in ("first page", "second page"):
        writer.append(PdfReader(BytesIO(make_text_pdf(text))))
    buf = BytesIO()
    writer.write(buf)
    real = PageObject.extract_text

    def flaky(page, *args, **kwargs):
        text = real(page, *args, **kwargs)
        if "first" in text:
            raise KeyError("/Widths")
        return text

    monkeypatch.setattr(PageObject, "extract_text", flaky)
    result = extract_pdf_text(buf.getvalue())
    assert (result.error, result.text) == (None, "second page")


def test_truncates_very_long_text(monkeypatch):
    monkeypatch.setattr("memclaw.bot.pdf.MAX_PDF_CHARS", 20)
    result = extract_pdf_text(make_text_pdf("abcdefghijklmnopqrstuvwxyz"))
    assert result.error is None
    assert result.truncated is True
    assert len(result.text) == 20


async def _no_links(_text: str) -> list[str]:
    return []


@pytest.mark.asyncio
async def test_pdf_prompt_marks_not_saved():
    inbound = Inbound.__new__(Inbound)
    inbound._link_notes = _no_links

    prompt = await inbound.pdf_prompt(
        "lease ends in June", filename="lease.pdf", caption="keep this", pdf_id=3,
    )
    assert prompt.startswith(
        "[PDF] lease.pdf\nThe original PDF file is saved (pdf id 3). "
        "Send it back with media_search and media_send.\nCaption: keep this\nlease ends in June\n"
    )
    assert "NOT been saved yet" in prompt


@pytest.mark.asyncio
async def test_pdf_prompt_summarizes_links_in_the_caption_only():
    seen: list[str] = []

    async def links(text: str) -> list[str]:
        seen.append(text)
        return []

    inbound = Inbound.__new__(Inbound)
    inbound._link_notes = links
    await inbound.pdf_prompt("see https://in-the-doc.example", filename="a.pdf")
    await inbound.pdf_prompt("see https://in-the-doc.example", filename="a.pdf", caption="from https://c.example")
    assert seen == ["from https://c.example"]


def test_registry_description_leads_with_name_and_caption():
    text = registry_description("lease.pdf", "x" * 20_000, "my lease", None)
    assert text.startswith("PDF: lease.pdf\nCaption: my lease\nxxx")
    assert registry_description("a.pdf", "", "", PDF_ENCRYPTED).startswith("PDF: a.pdf\n")


@pytest.mark.asyncio
async def test_pdf_prompt_notes_truncation():
    inbound = Inbound.__new__(Inbound)
    inbound._link_notes = _no_links

    prompt = await inbound.pdf_prompt("abc", filename="big.pdf", truncated=True)
    assert prompt.startswith("[PDF] big.pdf (text truncated to fit)\n")


def test_pdf_size_error():
    inbound = Inbound.__new__(Inbound)
    assert inbound.pdf_size_error(None) is None
    assert inbound.pdf_size_error(MAX_PDF_BYTES) is None
    assert inbound.pdf_size_error(MAX_PDF_BYTES + 1) == PDF_TOO_LARGE


@pytest.mark.asyncio
async def test_resent_pdf_is_found_by_its_new_caption(index, tmp_path):
    """Send a PDF, send it again with a new caption: one stored file, and a
    search for the new caption finds it (real index, offline embeddings)."""
    inbound = Inbound.__new__(Inbound)
    inbound.platform = "slack"
    inbound.agent = SimpleNamespace(index=index)
    inbound._link_notes = _no_links
    await index.media.store("slack", "/m/cat.jpg", "a cat asleep on the sofa")
    pdf = make_text_pdf("Rental agreement between the parties")

    first = await inbound.accept_pdf(pdf, filename="lease.pdf", caption="my lease", media_dir=tmp_path)
    query = await index.get_embedding("Belgrade flat")
    assert all(hit["kind"] != "pdf" or hit["score"] < 0.01 for hit in index.media.search(query))

    second = await inbound.accept_pdf(
        pdf, filename="lease.pdf", caption="Belgrade flat", media_dir=tmp_path,
    )
    assert first.prompt and second.prompt and "(pdf id 2)" in second.prompt
    assert len(list(tmp_path.glob("*.pdf"))) == 1
    top = index.media.search(query)[0]
    assert (top["id"], top["kind"], top["caption"]) == (2, "pdf", "my lease\nBelgrade flat")
