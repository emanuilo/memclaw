"""Tools for files received in chat (photos and PDFs): find stored ones and
queue them to be sent with the reply. Photos are stored by image_save;
PDFs are stored by the chat pipeline as they arrive."""

from __future__ import annotations

from typing import Any

from loguru import logger

from .context import Tool, ToolContext

# media_search: how many candidates the agent chooses from, and how much of
# each description it sees.
_MEDIA_CANDIDATES = 5
_MEDIA_DESCRIPTION_CHARS = 300
_KIND_LABEL = {"image": "photo", "pdf": "PDF"}

MEDIA_SEARCH: dict[str, Any] = {
    "name": "media_search",
    "description": (
        "Find photos and PDFs the user sent before, when they ask to retrieve, "
        "show, or send one. Searches both kinds; returns the closest matches "
        "with their ids, kind and descriptions; nothing is sent. Then call "
        "media_send with the ids of the files that are what the user asked for."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What the photo or PDF is about"},
        },
        "required": ["query"],
    },
}

MEDIA_SEND: dict[str, Any] = {
    "name": "media_send",
    "description": (
        "Send stored photos or PDFs to the user, by the ids media_search "
        "returned (or the pdf id from a [PDF] message). Pass only the files "
        "that match the request (e.g. just the passport when the user asks "
        "for their passport)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Ids from media_search or a pdf id",
            },
        },
        "required": ["ids"],
    },
}


def _format_matches(candidates: list[dict]) -> str:
    """The search reply: ids, kinds and descriptions, nothing sent."""
    if not candidates:
        return "No matching photos or PDFs found."
    lines = []
    for item in candidates:
        description = " ".join(item["description"].split())
        if len(description) > _MEDIA_DESCRIPTION_CHARS:
            description = description[:_MEDIA_DESCRIPTION_CHARS] + "…"
        kind = _KIND_LABEL.get(item.get("kind") or "image", item.get("kind"))
        lines.append(f"- id {item['id']} ({kind}, match {item['score']:.2f}): {description}")
    return (
        "Closest stored files, best first (nothing sent yet):\n"
        + "\n".join(lines)
        + "\nCall media_send with the ids of the ones the user asked for."
    )


async def media_search(ctx: ToolContext, args: dict) -> str:
    # Only files saved on this platform can be sent back on it (a
    # Telegram file_id means nothing to Slack). The terminal has no
    # platform and can describe files from anywhere.
    candidates = await ctx.search.search_media(
        args["query"], limit=_MEDIA_CANDIDATES, platform=ctx.platform,
    )
    logger.info("  → media_search result: {n} candidate(s)", n=len(candidates))
    return _format_matches(candidates)


async def media_send(ctx: ToolContext, args: dict) -> str:
    ids = [int(i) for i in args.get("ids") or []]
    files = ctx.index.media.get(ids, platform=ctx.platform)
    queued = {item["id"] for item in ctx.found_images}
    new = [item for item in files if item["id"] not in queued]
    ctx.found_images.extend(new)
    logger.info("  → media_send: {n} file(s) queued", n=len(new))
    missing = sorted(set(ids) - {item["id"] for item in files})
    note = f" No stored file with id {', '.join(map(str, missing))}." if missing else ""
    if not files:
        return "Nothing to send." + note
    return f"Sending {len(files)} file(s) with your reply." + note


TOOLS = [
    Tool(MEDIA_SEARCH, media_search, "Searching photos and PDFs", "query"),
    Tool(MEDIA_SEND, media_send, "Sending files"),
]
