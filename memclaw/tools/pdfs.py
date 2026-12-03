"""Tools for PDFs received in chat: find stored ones and queue them to be
sent with the reply. The chat pipeline stores each PDF as it arrives."""

from __future__ import annotations

from typing import Any

from loguru import logger

from .context import Tool, ToolContext
from .images import format_media_matches

_PDF_CANDIDATES = 5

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
    Tool(PDF_SEARCH, pdf_search, "Searching PDFs", "query"),
    Tool(PDF_SEND, pdf_send, "Sending PDFs"),
]
