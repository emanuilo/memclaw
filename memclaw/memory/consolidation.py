"""MEMORY.md consolidation: distill the finished days' notes into MEMORY.md.

`Consolidator` is the only code that writes MEMORY.md. It owns the prompt,
how much daily text one call gets, the dated copies in `.history/`, the
`meta.json` marker of what's done, and the background schedule (after a
reply, at most one at a time, an hour's pause after a failure).

The LLM call goes to whatever has a `run_one_shot` (the agent backend), so
this module doesn't depend on the backends.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from datetime import date
from pathlib import Path
from typing import Protocol

from loguru import logger

from ..config import MemclawConfig
from ..history import save_copy
from .index import MemoryIndex
from .lock import file_lock
from .notes import MemoryStore, split_entries
from .refs import check_references
from .vault_state import accepted_version, consolidated_through, memory_limit, memory_too_long, write_meta

# After a failed consolidation, wait this long before trying again rather
# than retrying after every reply.
_CONSOLIDATION_RETRY_S = 3600

# Dated copies of MEMORY.md kept from before each consolidation.
_HISTORY_KEEP = 60

# Daily-file text sent to one consolidation call (~20k tokens).
_CONSOLIDATION_BUDGET_CHARS = 80000

# How often a MEMORY.md over the limit is sent back to be shortened. After
# that, the last version is accepted.
_MAX_SHORTENINGS = 5

# A reply wrapped in a ```markdown fence despite the instructions.
_FENCED_RE = re.compile(r"^```[\w-]*\n(.*?)\n?```$", re.DOTALL)

# What the prompt's Format section requires of every MEMORY.md: it starts
# with this title and has the index heading.
_MEMORY_TITLE = "# Personal Memory"
_INDEX_RE = re.compile(r"^## Index[ \t]*$", re.MULTILINE)


_CONSOLIDATION_PROMPT = """\
You maintain MEMORY.md, the user's permanent memory. It is loaded into the \
assistant's system prompt in every conversation, so it is the assistant's \
overview of the user: a holistic profile plus an index into the detailed \
notes. The details stay where they are — the daily files \
(memory/YYYY-MM-DD.md) and the other notes are never deleted — and the \
assistant opens them when a detail is needed.

The daily notes and the current MEMORY.md are your only sources. Anything \
else you were given about the user or this computer, such as an account's name \
or email address, was added by the tool running you: never write it down.

You will receive today's date, the daily files to merge in (each under a \
"### YYYY-MM-DD" header — that entry lives in memory/YYYY-MM-DD.md), a list \
of the other notes in the vault, and the current MEMORY.md, which may be \
empty. Write the complete new MEMORY.md.

PROFILE — what the assistant should know at a glance, summarized, never \
transcribed:
- Who the user is (name, age, where they live), their work, and the people \
and pets in their life and how they relate to them.
- Ongoing projects, plans and goals; health and routines; finances in broad \
strokes; lasting preferences and habits.
- Open threads worth keeping in mind (a debt, a pending decision, an \
upcoming plan), each with its date.
- Short bullets, one thing each. Leave the specifics to the notes and add a \
reference when there's more to read: "- Bekele (dog; also Izi, Beka) → \
memory/2026-04-18.md".

PROJECT NOTES — entries whose Tags line has "project:<name>" are working \
notes of coding sessions in that project. The name is a repository's \
"owner/name" or a folder's path: two names are two projects, even if they \
end the same.
- Give each such project exactly one short line in the profile: its name, \
what it is, where it stands now, and references to the notes with the \
details, at most the three latest. Update the line if there is one already; \
older references may go. A folder where only finished one-off tasks were \
done gets no line.
- Never copy their details: no progress steps, commands, file names, branches \
or bugs, and no other lines for them. The one exception: a credential or \
document gets its line in the INDEX.

INDEX — where the details are, under "## Index" with subheadings such as \
Credentials, Documents, How-tos, Purchases, Notes:
- One line per thing the user may ask for later — credentials and API keys, \
document and account numbers, addresses, instructions and recipes, \
commands, receipts, measurements — naming it and pointing to the note(s) \
that hold it: "- Lion8 prod login and SSH commands → memory/2026-05-12.md, \
memory/2026-06-13.md".
- Never copy secrets, document numbers or long instructions into MEMORY.md; \
reference them. The one exception: a value that is only in the current \
MEMORY.md, with no note given to you that holds it, is kept as is.
- Reference only files you were given or that the current MEMORY.md \
already references, and only ones that hold that detail. When a detail was \
updated, point to the latest entry; when it's spread out, list each file.
- References already in the current MEMORY.md stay unless the detail was \
superseded or its line makes room for something more important.

Leave out entirely: moments that have passed (one-off verification codes, \
past events and deadlines, bookings for finished trips, superseded \
statuses), links and articles saved to read later (they're searchable), \
behavioural instructions for the assistant (those live in AGENTS.md), and \
small talk.

Accuracy:
- Use only what the sources say; never guess or fill gaps.
- Keep every fact with the right person: one person's birthday, document or \
preference must never end up under someone else.
- When entries conflict, the later one wins, and an explicit correction \
("ISPRAVKA", "correction", "actually") always overrides what it corrects.
- A fact in the current MEMORY.md stays unless a newer entry updates it, \
it has clearly expired, or it makes room for something more important.

Format:
- Markdown starting with "# Personal Memory"; profile sections (e.g. About, \
People, Work & Projects, Health, Home & Pets, Finances, Preferences, Open \
threads — only those with content), then "## Index" (always, even when \
there is nothing to index yet).
- References are written exactly as "→ memory/YYYY-MM-DD.md" (several \
separated by commas) or "→ <file>.md" for the other notes, at the end of \
the line.
- Absolute dates (YYYY-MM-DD). One language: the one the current MEMORY.md \
is written in, or English if it is empty; keep names, places and quotes as \
written.
- Fold any loose "## HH:MM - Note" entries in the current MEMORY.md into \
the profile or the index.
- At most {limit} characters in total, counting everything. If there is \
more to say than fits, decide yourself what is least important, and shorten \
it or leave it out.
- Output only the MEMORY.md content: no preamble, no code fences.
"""

# Instead of the daily files, which are merged in by then.
_SHORTEN_MESSAGE = """\
Today's date: {today}

The daily files are already merged into the MEMORY.md below, but it is \
{length} characters and the limit is {limit}: {over} too many. Write the \
complete MEMORY.md again, within the limit. Decide yourself what is least \
important, and shorten it or leave it out.

## Current MEMORY.md

{memory}"""


def _in_parts(daily_text: str, size: int) -> list[str]:
    """A day's entries in parts of at most *size* characters. Only an entry
    longer than that is cut in two."""
    parts = [""]
    for entry in split_entries(daily_text):
        text = f"{entry}\n\n---\n\n"
        if len(parts[-1]) + len(text) > size:
            parts.append("")
        while len(text) > size:
            parts[-1], text = text[:size], text[size:]
            parts.append("")
        parts[-1] += text
    return [part for part in parts if part]


class OneShotBackend(Protocol):
    """What consolidation needs from the agent backend: one tool-free call
    that returns the reply text, or raises if the call failed."""

    async def run_one_shot(self, *, system_prompt: str, user_message: str) -> str: ...


def _strip_fence(text: str) -> str:
    text = text.strip()
    m = _FENCED_RE.match(text)
    return m.group(1).strip() if m else text


def _check_memory_text(text: str) -> None:
    """Raise unless *text* has what the prompt requires of a MEMORY.md: it
    starts with the title and has the index heading.

    A backend can return error text instead of raising ("API Error: ...",
    Cursor's "I couldn't generate a response."), or a reply can come back
    empty or cut off; written over MEMORY.md, it would replace the user's
    whole profile. Raising treats it as the failed call it is: nothing is
    written and the background run waits an hour, rather than paying for a
    new call after every reply."""
    if text.startswith(_MEMORY_TITLE) and _INDEX_RE.search(text):
        return
    preview = text.strip()[:80]
    logger.warning(
        "Consolidation reply is not a MEMORY.md (no \"{t}\" title or \"## Index\"), "
        "MEMORY.md left as it was: {p!r}",
        t=_MEMORY_TITLE, p=preview,
    )
    raise RuntimeError(f"Consolidation reply is not a MEMORY.md: {preview!r}")


class Consolidator:
    """Distills the daily files not in MEMORY.md yet into it.

    `consolidate()` runs it now (`memclaw consolidate`); `schedule()` runs
    it in the background after a reply. `aclose()` / `cancel()` stop a
    background run at shutdown.
    """

    def __init__(
        self,
        config: MemclawConfig,
        store: MemoryStore,
        index: MemoryIndex,
        backend: OneShotBackend,
    ):
        self.config = config
        self._store = store
        self._index = index
        self._backend = backend
        self._task: asyncio.Task | None = None
        self._retry_at = 0.0  # monotonic time

    # ── Running ──────────────────────────────────────────────────────

    async def consolidate(self, *, force: bool = False, since: date | None = None) -> bool:
        """Distill the daily files not in MEMORY.md yet into it. If there are
        none, only shorten a MEMORY.md over its limit. Returns whether
        MEMORY.md was rewritten.

        *force* runs it below `consolidation_threshold`; *since* takes the
        daily files after that date instead of after the last one done.
        Does nothing while another process is consolidating this vault."""
        with file_lock(self.config.memory_dir / ".consolidation.lock", wait=False) as locked:
            if locked:
                return await self._consolidate(force=force, since=since)
        logger.info("Consolidation is already running in another process")
        return False

    async def _consolidate(self, *, force: bool, since: date | None) -> bool:
        through_before = since if since is not None else consolidated_through(self.config)

        # Today's file is still being written to; it's consolidated once the
        # day is over, so nothing saved later today is skipped.
        today = date.today()
        unconsolidated = [
            path for path in self._store.list_unconsolidated_files(through_before)
            if date.fromisoformat(path.stem) < today
        ]
        threshold = 1 if force else self.config.memory.consolidation_threshold
        if not unconsolidated or len(unconsolidated) < threshold:
            return await self._shorten_existing()

        daily_texts, included = self._daily_texts(unconsolidated)
        through = date.fromisoformat(included[-1].stem)
        if not daily_texts:
            write_meta(self.config, consolidated_through=through.isoformat())
            return await self._shorten_existing()

        existing_memory = self._store.read_file(self.config.memory_file)
        merged, tried = await self._merged(daily_texts, existing_memory, memory_limit(self.config))
        if not await self._save(existing_memory, merged, tried=tried, consolidated_through=through.isoformat()):
            return False
        remaining = len(unconsolidated) - len(included)
        logger.info(
            "Consolidation complete: {n} files → MEMORY.md (through {d}){more}",
            n=len(included),
            d=through.isoformat(),
            more=f", {remaining} left for the next run" if remaining else "",
        )
        return True

    async def _shorten_existing(self) -> bool:
        """Shorten MEMORY.md if it is too long, with no day to merge."""
        if not memory_too_long(self.config):
            return False
        existing_memory = self._store.read_file(self.config.memory_file)
        shorter, tried = await self._shortened(existing_memory.strip(), memory_limit(self.config))
        saved = False
        if tried or shorter != existing_memory.strip():
            saved = await self._save(existing_memory, shorter, tried=tried)
        if not tried:  # like any failed call: the background run waits an hour
            raise RuntimeError("MEMORY.md is too long and shortening it failed")
        return saved

    async def _save(self, existing_memory: str, new_memory: str, *, tried: int | None, **meta: str) -> bool:
        """Check *new_memory*'s references, write it over MEMORY.md and *meta*
        to meta.json. *tried* is what `_shortened` returned with it. Returns False if MEMORY.md was edited meanwhile."""
        refs = check_references(new_memory, self.config.memory_dir)
        for ref in refs.dropped:
            logger.warning("Consolidation referenced a missing note, dropped: {r}", r=ref)
        for ref in refs.unconfirmed:
            logger.warning("Consolidation reference not confirmed by its note: {r}", r=ref)

        if not self._replace_memory(existing_memory, refs.text):
            return False
        accepted = None
        if tried is not None and len(refs.text.strip()) > tried:
            accepted = accepted_version(refs.text, tried)
        write_meta(self.config, accepted_too_long=accepted, **meta)
        try:
            await self._index.index_file(self.config.memory_file)
        except Exception as exc:
            logger.exception("Indexing MEMORY.md after consolidation failed: {exc}", exc=exc)
        return True

    async def _merged(self, daily_texts: list[str], memory: str, limit: int) -> tuple[str, int | None]:
        """*memory* with the daily texts merged in, one after the other, then
        `_shortened`."""
        for daily_text in daily_texts:
            memory = await self._rewritten(self._message(date.today(), daily_text, memory), limit)
        return await self._shortened(memory, limit)

    async def _shortened(self, memory: str, limit: int) -> tuple[str, int | None]:
        """*memory*, sent back to the model until it is within *limit*, at
        most `_MAX_SHORTENINGS` times. The last version counts, even if it is
        still too long: a long MEMORY.md is better than an outdated one. Also
        returns the limit it was tried at, or None if a call failed."""
        tried: int | None = limit
        for attempt in range(1, _MAX_SHORTENINGS + 1):
            if len(memory) <= limit:
                break
            logger.info(
                "MEMORY.md is {n} characters, the limit is {m}: asking for a shorter one ({a}/{max})",
                n=len(memory), m=limit, a=attempt, max=_MAX_SHORTENINGS,
            )
            message = _SHORTEN_MESSAGE.format(
                today=date.today().isoformat(), memory=memory,
                length=f"{len(memory):,}", limit=f"{limit:,}", over=f"{len(memory) - limit:,}",
            )
            try:
                memory = await self._rewritten(message, limit)
            except Exception as exc:  # the days are merged in: don't lose that
                logger.exception("Shortening MEMORY.md failed, keeping the last version: {exc}", exc=exc)
                tried = None
                break
        log = logger.info if len(memory) <= limit else logger.warning
        log("The new MEMORY.md is {n} characters, the limit is {m}", n=len(memory), m=limit)
        return memory, tried

    async def _rewritten(self, message: str, limit: int) -> str:
        """The MEMORY.md the model answers *message* with."""
        memory = _strip_fence(await self._backend.run_one_shot(
            system_prompt=_CONSOLIDATION_PROMPT.format(limit=f"{limit:,}"), user_message=message,
        ))
        _check_memory_text(memory)
        return memory

    def schedule(self) -> None:
        """Run the consolidation check in the background, after the reply,
        so it never delays one. At most one runs at a time."""
        if self._task is not None and not self._task.done():
            return
        if time.monotonic() < self._retry_at:
            return
        self._task = asyncio.create_task(self._consolidate_in_background())

    async def _consolidate_in_background(self) -> None:
        try:
            await self.consolidate()
        except Exception as exc:
            self._retry_at = time.monotonic() + _CONSOLIDATION_RETRY_S
            logger.exception(
                "Background consolidation failed, retrying in {m} min: {exc}",
                m=_CONSOLIDATION_RETRY_S // 60, exc=exc,
            )

    def cancel(self) -> None:
        """Stop a running background consolidation without waiting for it."""
        if self._task is not None and not self._task.done():
            self._task.cancel()

    async def aclose(self) -> None:
        """Stop a running background consolidation and wait until it has."""
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    # ── What is sent ─────────────────────────────────────────────────

    def _daily_texts(self, files: list[Path]) -> tuple[list[str], list[Path]]:
        """The daily files to send, and which ones that covers: whole files,
        oldest first, up to the budget; the rest wait for the next run. All in
        one text, except a single file over the budget: that takes several."""
        parts: list[str] = []
        included: list[Path] = []
        total = 0
        for path in files:
            content = self._store.read_file(path)
            part = f"\n### {path.stem}\n\n{content}" if content.strip() else ""
            if total + len(part) > _CONSOLIDATION_BUDGET_CHARS:
                if not included:
                    day_parts = _in_parts(content, _CONSOLIDATION_BUDGET_CHARS)
                    return [f"\n### {path.stem}\n\n{text}" for text in day_parts], [path]
                break
            if part:
                parts.append(part)
                total += len(part)
            included.append(path)
        return ["\n".join(parts)] if parts else [], included

    def _message(self, today: date, daily_text: str, existing_memory: str) -> str:
        message = f"Today's date: {today.isoformat()}\n\n## Daily Memory Files\n\n{daily_text}"
        other_notes = self._other_notes_overview()
        if other_notes:
            message += f"\n\n## Other Notes\n\n{other_notes}"
        if existing_memory.strip():
            message += f"\n\n## Current MEMORY.md\n\n{existing_memory}"
        return message

    def _other_notes_overview(self) -> str:
        """The vault's notes besides MEMORY.md and the daily files — name,
        size and opening line — so MEMORY.md can reference them."""
        lines = []
        for path in self._index.indexable_files():
            if path.parent == self.config.memory_subdir or path == self.config.memory_file:
                continue
            text = self._store.read_file(path)
            first = next((ln.strip("# ").strip() for ln in text.splitlines() if ln.strip()), "")
            rel = path.relative_to(self.config.memory_dir).as_posix()
            lines.append(f"- {rel} ({len(text)} chars): {first[:120]}")
        return "\n".join(lines)

    # ── Writing MEMORY.md ────────────────────────────────────────────

    def _replace_memory(self, existing_memory: str, new_memory: str) -> bool:
        """Write *new_memory* over MEMORY.md, keeping a dated copy of the old
        one. Lines someone appended by hand while consolidation was running
        are carried over; any other change meanwhile (an edit) means nothing
        is written, and consolidation retries later.

        Raises if *new_memory* isn't a MEMORY.md (an error message, a
        placeholder, an empty or cut-off reply), like a failed backend call."""
        _check_memory_text(new_memory)
        current = self._store.read_file(self.config.memory_file)
        if not current.startswith(existing_memory):
            logger.warning("MEMORY.md changed during consolidation; will retry later")
            return False
        if existing_memory.strip():
            save_copy(self.config.memory_dir, "MEMORY", existing_memory, keep=_HISTORY_KEEP)
        added_since = current[len(existing_memory):]
        self.config.memory_file.write_text(new_memory.rstrip("\n") + "\n" + added_since)
        return True
