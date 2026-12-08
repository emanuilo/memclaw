"""The tool for saving a photo with the agent's description of it. Finding
and sending stored photos (and PDFs) back is in `media`."""

from __future__ import annotations

from typing import Any

from loguru import logger

from .context import Tool, ToolContext, index_written

IMAGE_SAVE: dict[str, Any] = {
    "name": "image_save",
    "description": (
        "Save an image with your description so it can be retrieved later. "
        "You MUST call this when you receive an image with a media_ref in "
        "the prompt, or when the user shares a local image path. Describe "
        "the image in detail and pass the media_ref verbatim."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "description": {"type": "string", "description": "Detailed image description"},
            "media_ref": {
                "type": "string",
                "description": "Opaque reference (file_id, local path, etc.) from the prompt",
            },
            "caption": {"type": "string", "description": "Optional caption"},
        },
        "required": ["description", "media_ref"],
    },
}


async def image_save(ctx: ToolContext, args: dict) -> str:
    description: str = args["description"]
    media_ref: str = args["media_ref"]
    caption: str = args.get("caption", "")
    platform = ctx.platform or "local"

    combined = f"Image: {description}"
    if caption:
        combined += f" Caption: {caption}"
    # Register the image first: it needs an embedding, and if that fails
    # nothing has been written yet, so a retry doesn't save the note twice.
    await ctx.index.media.store(
        platform=platform,
        media_ref=media_ref,
        description=combined,
        caption=caption,
    )
    store_path = ctx.store.save(combined, entry_type="image")
    await index_written(ctx, store_path)
    logger.info(
        "  → image_save({platform}) result: {desc}",
        platform=platform, desc=description[:100],
    )
    return f"Image saved: {description[:100]}"


TOOLS = [
    Tool(IMAGE_SAVE, image_save, "Saving the image"),
]
