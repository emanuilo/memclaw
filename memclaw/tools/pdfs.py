"""Tools for PDFs received in chat: register one that failed to register
on its own, find stored ones, and queue them to be sent with the reply."""

from __future__ import annotations

from typing import Any

from loguru import logger

from .context import Tool, ToolContext, index_written
from .images import format_media_matches

_PDF_CANDIDATES = 5

PDF_SAVE: dict[str, Any] = {
    "name": "pdf_save",
    "description": (
        "Register a PDF the user sent so it can be sent back later. "
        "Call this only when the prompt says the file is saved at media_ref "
        "but gives no pdf id. Pass media_ref verbatim and a short description."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "description": {"type": "string", "description": "What the PDF is"},
            "media_ref": {
                "type": "string",
                "description": "Opaque reference (file_id or local path) from the prompt",
            },
            "filename": {"type": "string", "description": "Original file name, if known"},
            "caption": {"type": "string", "description": "Optional caption"},
        },
        "required": ["description", "media_ref"],
    },
}

PDF_SEARCH: dict[str, Any] = {
    "name": "pdf_search",
    "description": (
        "Find previously stored PDFs when the user asks to retrieve or send "
        "one back. Returns the closest matches with their ids; nothing is "
        "sent. Then call pdf_send with the ids of the PDFs they asked for."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query for PDFs"},
        },
        "required": ["query"],
    },
}

PDF_SEND: dict[str, Any] = {
    "name": "pdf_send",
    "description": (
        "Send stored PDFs to the user, by the ids pdf_search returned "
        "(or the pdf id from the prompt when they just sent it). "
        "Pass only the files that match the request."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "PDF ids from pdf_search or the prompt",
            },
        },
        "required": ["ids"],
    },
}


async def pdf_save(ctx: ToolContext, args: dict) -> str:
    description: str = args["description"]
    media_ref: str = args["media_ref"]
    caption: str = args.get("caption", "")
    filename: str = args.get("filename") or "document.pdf"
    platform = ctx.platform or "local"
    combined = f"PDF: {description}"
    if caption:
        combined += f" Caption: {caption}"
    pdf_id = await ctx.index.store_platform_image(
        platform, media_ref, combined, caption,
        kind="pdf", filename=filename,
    )
    store_path = ctx.store.save(combined, entry_type="pdf")
    note = await index_written(ctx, store_path)
    logger.info("  → pdf_save({platform}) id {pdf_id}", platform=platform, pdf_id=pdf_id)
    return f"PDF saved (id {pdf_id}): {description[:100]}{note}"


async def pdf_search(ctx: ToolContext, args: dict) -> str:
    candidates = await ctx.search.search_images(
        args["query"], limit=_PDF_CANDIDATES, platform=ctx.platform, kind="pdf",
    )
    logger.info("  → pdf_search result: {n} candidate(s)", n=len(candidates))
    return format_media_matches(candidates, noun="PDFs", send_tool="pdf_send")


async def pdf_send(ctx: ToolContext, args: dict) -> str:
    ids = [int(i) for i in args.get("ids") or []]
    pdfs = ctx.index.get_platform_images(ids, platform=ctx.platform, kind="pdf")
    queued = {item["id"] for item in ctx.found_images}
    new = [item for item in pdfs if item["id"] not in queued]
    ctx.found_images.extend(new)
    logger.info("  → pdf_send: {n} PDF(s) queued", n=len(new))
    missing = sorted(set(ids) - {item["id"] for item in pdfs})
    note = f" No stored PDF with id {', '.join(map(str, missing))}." if missing else ""
    if not pdfs:
        return "Nothing to send." + note
    return f"Sending {len(pdfs)} PDF(s) with your reply." + note


TOOLS = [
    Tool(PDF_SAVE, pdf_save, "Saving the PDF"),
    Tool(PDF_SEARCH, pdf_search, "Searching PDFs", "query"),
    Tool(PDF_SEND, pdf_send, "Sending PDFs"),
]
