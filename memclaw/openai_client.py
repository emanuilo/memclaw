"""The one module that talks to OpenAI.

Memclaw uses three OpenAI capabilities:

  - embeddings (text-embedding-3-small) — search/storage
  - chat (gpt-5-mini)                   — link summarization
  - audio.transcriptions (whisper-1)    — voice messages

Everything else calls `OpenAIClient`. A brand-new project on the OpenAI
platform may have any of these models disabled, so `probe_openai` (the
`memclaw doctor` check) makes a minimal call to each one and reports which
work.
"""

from __future__ import annotations

import struct
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from openai import AsyncOpenAI, BadRequestError

CHAT_MODEL = "gpt-5-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
WHISPER_MODEL = "whisper-1"

# Texts to embed in one request: OpenAI limits a request's texts and tokens.
EMBEDDING_BATCH = 32
# How long a refused text isn't sent again; it may have been a passing problem.
REFUSAL_PAUSE_S = 3600


class TextRefusedError(Exception):
    """OpenAI answered 400: most likely it won't embed these texts at all."""


class EmbeddingUnavailableError(Exception):
    """OpenAI refuses any text at the moment, e.g. at a billing limit."""


class OpenAIClient:
    """The OpenAI calls Memclaw makes. Errors from the SDK are raised as is,
    except `TextRefusedError`."""

    def __init__(self, api_key: str):
        self._sdk = AsyncOpenAI(api_key=api_key)

    async def embed(self, texts: list[str], *, model: str = EMBEDDING_MODEL) -> list[list[float]]:
        """One embedding vector per text, in order; at most `EMBEDDING_BATCH`."""
        try:
            response = await self._sdk.embeddings.create(model=model, input=texts)
        except BadRequestError as exc:
            raise TextRefusedError(f"OpenAI refuses to embed it: {exc.message}") from exc
        return [item.embedding for item in response.data]

    async def transcribe(self, audio: bytes, *, filename: str, mime_type: str) -> str:
        """Speech to text with Whisper; *filename*'s extension tells OpenAI the format."""
        result = await self._sdk.audio.transcriptions.create(
            model=WHISPER_MODEL, file=(filename, audio, mime_type),
        )
        return result.text

    async def chat(self, messages: list) -> str:
        """A short answer from the small chat model ("" if it gives none).

        *messages* are OpenAI chat messages: ``{"role": ..., "content": ...}``.
        """
        response = await self._sdk.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            reasoning_effort="low",
            max_completion_tokens=300,
        )
        return response.choices[0].message.content or ""

    async def close(self) -> None:
        await self._sdk.close()


class PartwiseEmbedder:
    """Embeds any number of texts, and remembers which ones OpenAI refuses:
    those aren't sent again for `REFUSAL_PAUSE_S`."""

    def __init__(self) -> None:
        self._refused: dict[str, tuple[float, str]] = {}  # when and why, by text

    async def embed(
        self, client: OpenAIClient, texts: list[str], *, model: str,
    ) -> AsyncIterator[list[tuple[int, list[float]]]]:
        """After each request, the vectors it gave with their text's position.
        In parts, as a long note may be over the limit of one request, and a
        caller that is stopped has the parts so far.

        Raises TextRefusedError at the end if any text was refused, and
        EmbeddingUnavailableError at once if OpenAI refuses any text."""
        wanted = [i for i, text in enumerate(texts) if not self._is_paused(text)]
        missing = set(range(len(texts)))
        for start in range(0, len(wanted), EMBEDDING_BATCH):
            async for accepted in self._embed_part(client, texts, wanted[start:start + EMBEDDING_BATCH], model):
                missing -= {i for i, _ in accepted}
                yield accepted
        if missing:
            # No reason if the same text was accepted meanwhile, in another call.
            _, reason = self._refused.get(texts[min(missing)], (0.0, "OpenAI refused to embed it"))
            raise TextRefusedError(reason)

    async def _embed_part(
        self, client: OpenAIClient, texts: list[str], part: list[int], model: str, *, probed: bool = False,
    ) -> AsyncIterator[list[tuple[int, list[float]]]]:
        """One request, or if it's refused, one for each half, down to the
        texts at fault."""
        try:
            vectors = await client.embed([texts[i] for i in part], model=model)
        except TextRefusedError as exc:
            reason = str(exc)
        else:
            for i in part:
                self._refused.pop(texts[i], None)
            yield list(zip(part, vectors))
            return
        if not probed or len(part) == 1:  # never blame a text for a limit reached meanwhile
            await _check_not_all_refused(client, model)
        if len(part) == 1:
            self._refused[texts[part[0]]] = (time.monotonic(), reason)
            return
        half = len(part) // 2
        for side in (part[:half], part[half:]):
            async for accepted in self._embed_part(client, texts, side, model, probed=True):
                yield accepted

    def _is_paused(self, text: str) -> bool:
        return text in self._refused and time.monotonic() - self._refused[text][0] < REFUSAL_PAUSE_S


async def _check_not_all_refused(client: OpenAIClient, model: str) -> None:
    try:
        await client.embed(["test"], model=model)
    except TextRefusedError as exc:
        raise EmbeddingUnavailableError(str(exc)) from exc


# ── The `memclaw doctor` probe ───────────────────────────────────────


@dataclass
class ProbeOutcome:
    name: str
    model: str
    ok: bool
    error: str | None = None


@dataclass
class ProbeReport:
    embedding: ProbeOutcome
    chat: ProbeOutcome
    whisper: ProbeOutcome

    @property
    def all_ok(self) -> bool:
        return self.embedding.ok and self.chat.ok and self.whisper.ok

    def __iter__(self):
        yield self.embedding
        yield self.chat
        yield self.whisper


def _silent_wav(seconds: float = 0.5, rate: int = 8000) -> bytes:
    """Build a minimal silent WAV (8-bit PCM, mono) for the whisper probe."""
    n = int(seconds * rate)
    data = b"\x80" * n  # 8-bit unsigned silence is centered at 128
    header = b"RIFF" + struct.pack("<I", 36 + n) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate, 1, 8)
    header += b"data" + struct.pack("<I", n)
    return header + data


def _short(err: BaseException, limit: int = 180) -> str:
    msg = str(err)
    return msg if len(msg) <= limit else msg[:limit] + "..."


async def _probe_embedding(client: OpenAIClient) -> ProbeOutcome:
    try:
        await client.embed(["ok"])
        return ProbeOutcome("Embeddings (search)", EMBEDDING_MODEL, True)
    except Exception as exc:
        return ProbeOutcome("Embeddings (search)", EMBEDDING_MODEL, False, _short(exc))


async def _probe_chat(client: OpenAIClient) -> ProbeOutcome:
    try:
        await client.chat([{"role": "user", "content": "ok"}])
        return ProbeOutcome("Chat (link summaries)", CHAT_MODEL, True)
    except Exception as exc:
        return ProbeOutcome("Chat (link summaries)", CHAT_MODEL, False, _short(exc))


async def _probe_whisper(client: OpenAIClient) -> ProbeOutcome:
    """Whisper is harder to probe — a real audio file is needed.

    We send 0.5s of silence and inspect the result:
      - 200            → access confirmed.
      - 400 bad input  → access confirmed (key works, OpenAI just rejected our file).
      - Anything else  → treat as failure and surface the error.
    """
    try:
        await client.transcribe(_silent_wav(), filename="probe.wav", mime_type="audio/wav")
        return ProbeOutcome("Audio (voice messages)", WHISPER_MODEL, True)
    except Exception as exc:
        status = getattr(exc, "status_code", None) or getattr(
            getattr(exc, "response", None), "status_code", None
        )
        # A 400 on a clearly-valid request means OpenAI accepted our auth and
        # model choice but didn't like the audio itself — proves access.
        if status == 400:
            return ProbeOutcome("Audio (voice messages)", WHISPER_MODEL, True)
        return ProbeOutcome("Audio (voice messages)", WHISPER_MODEL, False, _short(exc))


async def probe_openai(api_key: str) -> ProbeReport:
    client = OpenAIClient(api_key)
    try:
        embedding = await _probe_embedding(client)
        chat = await _probe_chat(client)
        whisper = await _probe_whisper(client)
    finally:
        await client.close()
    return ProbeReport(embedding=embedding, chat=chat, whisper=whisper)
