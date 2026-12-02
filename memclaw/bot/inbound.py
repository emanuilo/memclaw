"""What every chat platform does with a message, apart from the platform I/O.

A platform module receives a message, downloads its media and sends the
reply. Everything in between is here: voice to text, PDF text extraction,
link summaries, the prompt the agent gets, the agent call, and reminder
delivery.

The prompt texts are part of the agent's instructions (AGENTS.md tells it
that content marked "NOT been saved yet" is for it to save or not), so they
are written once, here.
"""

from __future__ import annotations

import base64
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Collection

from loguru import logger

from ..agent import MemclawAgent
from ..backends.base import ProgressCallback
from ..config import MemclawConfig
from ..openai_client import OpenAIClient
from ..reminders import ReminderScheduler
from .links import LinkProcessor
from .pdf import (
    MAX_PDF_BYTES,
    PDF_KEPT,
    PDF_TOO_LARGE,
    PdfText,
    extract_pdf_text,
    is_hard_reject,
    registry_description,
)

TRANSCRIPTION_FAILED = (
    "I couldn't transcribe that voice message. "
    "If you set up Memclaw recently, run `memclaw doctor` to check "
    "your OpenAI key has access to the whisper-1 model."
)
NEW_CONVERSATION = "Started a new conversation."


@dataclass(frozen=True)
class PdfIntake:
    """What to do with a PDF that was small enough to download.

    *reply* is a message for the user and ends the turn (no agent). *prompt*
    is the agent turn for a PDF whose text was extracted.
    """

    reply: str | None = None
    prompt: str | None = None

SendText = Callable[[str, str], Awaitable[None]]  # (chat id, text)


def is_allowed(who: object, allowlist: Collection) -> bool:
    """Whether *who* may use the bot: only those on the allowlist, so an
    empty allowlist lets nobody in (on every platform that has one)."""
    return who in allowlist


def save_media(media_dir: Path, data: bytes, ext: str) -> Path:
    """Keep a received file under a platform's media dir (a random name), so
    the agent can refer to it and send it back later."""
    path = media_dir / f"{uuid.uuid4().hex}{ext}"
    path.write_bytes(data)
    return path


def _link_note(url: str, summary: str) -> str:
    return (
        f"\n[Link summary] {url}: {summary}"
        "\nThis summary has NOT been saved yet. Save it if the content is worth remembering."
    )


class Inbound:
    """The agent, its reminder scheduler and the message pipeline of one platform."""

    def __init__(self, config: MemclawConfig, platform: str):
        self.platform = platform
        self.openai = OpenAIClient(config.openai.api_key)
        self.links = LinkProcessor(self.openai)
        self.scheduler = ReminderScheduler(config)
        self.agent = MemclawAgent(config, platform=platform, scheduler=self.scheduler)

    # ── Prompts ──────────────────────────────────────────────────────

    async def _link_notes(self, text: str) -> list[str]:
        links = await self.links.process_links(text)
        return [_link_note(link["url"], link["summary"]) for link in links if link.get("summary")]

    async def text_prompt(self, text: str, *, quoted: str = "") -> str:
        """A text message (and the message it replies to, if any), plus a
        summary of each link in it."""
        parts = [f"[Replying to message] {quoted}"] if quoted else []
        return "\n".join([*parts, text, *await self._link_notes(text)])

    async def photo_prompt(self, media_ref: str, caption: str) -> str:
        """*media_ref* is how the agent refers to the image (image_save)."""
        prompt = f"User sent a photo. media_ref={media_ref}"
        if caption:
            prompt += f"\nCaption: {caption}" + "".join(await self._link_notes(caption))
        return prompt

    async def voice_prompt(self, transcript: str) -> str:
        # The transcription is NOT pre-saved: the agent decides.
        return (
            f"[Voice message] {transcript}"
            "\nThis transcription has NOT been saved yet. Save it if the content is worth remembering."
            + "".join(await self._link_notes(transcript))
        )

    def pdf_size_error(self, size: int | None) -> str | None:
        """User-facing error when *size* (bytes) is known and over the limit."""
        if size is not None and size > MAX_PDF_BYTES:
            return PDF_TOO_LARGE
        return None

    def read_pdf(self, data: bytes) -> PdfText:
        """Text from a PDF, or a PdfText.error the platform should reply with."""
        return extract_pdf_text(data)

    @staticmethod
    def discard_pdf(result: PdfText) -> str | None:
        """The reply for a PDF we refuse to keep (oversized or corrupt)."""
        if is_hard_reject(result.error):
            return result.error
        return None

    async def finish_pdf(
        self, result: PdfText, *, media_ref: str, filename: str, caption: str = "",
    ) -> PdfIntake:
        """Register a keepable PDF (text, encrypted, or image-only) and say
        what the platform should do next. The caller has already rejected
        oversized and corrupt files."""
        pdf_id = await self._register_pdf(
            media_ref=media_ref, filename=filename, caption=caption,
            description=registry_description(filename, result.text, caption, result.error),
        )
        if result.error:
            reply = result.error
            if pdf_id is not None:
                reply = f"{reply}\n\n{PDF_KEPT}"
            return PdfIntake(reply=reply)
        return PdfIntake(prompt=await self.pdf_prompt(
            result.text, filename=filename, caption=caption, truncated=result.truncated,
            media_ref=media_ref, pdf_id=pdf_id,
        ))

    async def _register_pdf(
        self, *, media_ref: str, filename: str, caption: str, description: str,
    ) -> int | None:
        """Store the file reference (like a photo's media_ref) and a one-line
        memory note that points at it. The extracted text itself is left for
        the agent. None if the registry write failed."""
        try:
            pdf_id = await self.agent.index.store_platform_image(
                self.platform, media_ref, description, caption or None,
                kind="pdf", filename=filename,
            )
        except Exception as exc:
            logger.exception("PDF registration failed: {exc}", exc=exc)
            return None
        try:
            path = self.agent.store.save(
                f"PDF file kept: {filename} (pdf id {pdf_id}).", entry_type="pdf",
            )
            await self.agent.index.index_file(path)
        except Exception as exc:
            logger.exception("PDF memory note failed: {exc}", exc=exc)
        return int(pdf_id)

    async def pdf_prompt(
        self,
        text: str,
        *,
        filename: str = "document.pdf",
        caption: str = "",
        truncated: bool = False,
        media_ref: str = "",
        pdf_id: int | None = None,
    ) -> str:
        """Extracted PDF text for the agent. The file is already stored;
        the text is not, so the agent decides whether to save it."""
        header = f"[PDF] {filename}"
        if truncated:
            header += " (text truncated to fit)"
        parts = [header]
        if media_ref:
            parts.append(f"media_ref={media_ref}")
            if pdf_id is not None:
                parts.append(
                    f"The original PDF file is saved (pdf id {pdf_id}). "
                    "Send it back with pdf_search and pdf_send."
                )
            else:
                parts.append(
                    "The original PDF file is saved at media_ref. "
                    "Call pdf_save with that media_ref so it can be sent back."
                )
        if caption:
            parts.append(f"Caption: {caption}")
        parts.append(text)
        parts.append(
            "This PDF text has NOT been saved yet. Save it if the content is worth remembering."
        )
        body = "\n".join(parts)
        return body + "".join(await self._link_notes(f"{caption}\n{text}"))

    async def transcribe(self, audio: bytes, *, filename: str, mime_type: str) -> str | None:
        """The voice message's text, or None if Whisper failed (logged; the
        platform replies with TRANSCRIPTION_FAILED)."""
        try:
            return await self.openai.transcribe(audio, filename=filename, mime_type=mime_type)
        except Exception as exc:
            logger.exception("Whisper transcription failed: {exc}", exc=exc)
            return None

    # ── The agent ────────────────────────────────────────────────────

    async def ask(
        self,
        prompt: str,
        *,
        chat_id: str,
        image: tuple[bytes, str] | None = None,
        on_tool: ProgressCallback | None = None,
    ) -> tuple[str, list[dict]]:
        """Run one agent turn. *image* is (bytes, media type). Returns the
        reply text and the stored images the agent chose to send back."""
        data, media_type = image or (None, "image/jpeg")
        return await self.agent.handle(
            prompt,
            image_b64=base64.b64encode(data).decode("utf-8") if data is not None else None,
            image_media_type=media_type,
            chat_id=chat_id,
            on_tool=on_tool,
        )

    async def new_conversation(self, chat_id: str) -> str:
        """The `/new` command; returns the reply."""
        await self.agent.reset_conversation(chat_id)
        return NEW_CONVERSATION

    def deliver_reminders(self, send: SendText) -> None:
        """Send this platform's due reminders with *send*; the chat's next
        turn then knows about the reminder (for a reply to it)."""
        async def deliver(chat_id: str, text: str) -> None:
            await send(chat_id, text)
            self.agent.record_reminder_fired(text, chat_id)

        self.scheduler.register_delivery(self.platform, deliver)

    # ── Lifecycle ────────────────────────────────────────────────────

    async def start(self) -> None:
        """Index the vault, keep it in sync, start firing reminders."""
        await self.agent.start()
        await self.agent.start_background_sync(interval=60)
        self.scheduler.start()

    async def aclose(self) -> None:
        await self.agent.aclose()
        self.scheduler.close()
