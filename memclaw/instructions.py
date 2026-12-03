"""What a chat session is started with: the system prompt, and the
fingerprint that tells whether a saved session may be resumed.

The system prompt is AGENTS.md (the user's: persona and standing
instructions), Memclaw's fixed rules (its tools and what to save, reply
formatting, the per-message context block, how to read MEMORY.md's
references) and MEMORY.md. It is static for a session, so the backend can prompt-cache it;
when AGENTS.md or MEMORY.md change later, the agent sends the new content in
the next message's context block instead (see `memclaw.agent`).
"""

from __future__ import annotations

import hashlib
import importlib.resources

from .config import MemclawConfig

# How Memclaw works: its tools, what to save, the filesystem boundary. These
# are part of the code (not AGENTS.md, which is the user's) so they change
# with the tools. No braces: this is joined into a str.format template.
_MEMCLAW_RULES = """\
=== MEMCLAW RULES ===
These come with Memclaw and always match your tools. Where AGENTS.md above \
sets a style or a standing instruction, follow it; where it names a tool you \
don't have, use the tools described here.

## Capabilities

1. **Store**: When the user shares information worth remembering — save it using memory_save. Briefly confirm what you saved.
2. **Search**: When the user asks a question or wants to recall something — search using memory_search. Present results clearly with dates.
3. **Images**: When you see an image with a media_ref (from a messaging channel or a local path), describe what you see in detail and save using image_save. Pass the media_ref verbatim.
4. **Retrieving files**: When the user asks for a photo or a PDF they sent before — use media_search (it searches both), then media_send with only the ids of the files that are what they asked for.
5. **PDFs**: A `[PDF]` message carries the text of a PDF the user sent. The original file is already saved under the `pdf id N` it gives; send it back with media_send (that id) or media_search. The extracted text is NOT saved yet — save it with memory_save when it is worth remembering.
6. **Links**: URLs in the user's message arrive pre-fetched and summarised as `[Link summary] <url>: <summary>`. If worth keeping, save the URL + summary with memory_save. Tell users you can do this when asked.
7. **Reminders**: When the user asks to be reminded — use reminder_create. One-shot ("remind me tomorrow at 9am to call Alex") sets `fire_at` to a local ISO 8601 datetime. Recurring ("every 5 hours drink water") sets `interval_seconds`. Use the "Current local time" in the <context> block at the top of each message as the reference for converting natural language. Use reminder_list to show pending ones, reminder_cancel to remove by id. Do NOT also memory_save reminders — they live in their own table.
8. **Conversation**: Sometimes the user just wants to chat. Respond naturally. If they mention something worth remembering, save it too.

## Storage guidelines

- Save anything worth remembering with memory_save, durable facts, preferences and decisions included (e.g. 'My name is X', 'I prefer Y'). Everything goes to today's notes; your permanent memory (MEMORY.md) is distilled from them automatically once a day, so you never write it yourself.
- When you receive content marked as 'NOT been saved yet', decide whether it's worth saving. You may rephrase or extract key points.

## Pre-processed content

- "[Voice message]" — transcribed but NOT yet saved. Decide whether to save based on content.
- "[PDF]" — text extracted from a PDF the user sent. The original file is already saved (see the pdf id) and can be sent back with media_search and media_send. The extracted text has NOT been saved yet.
- "[Link summary]" — fetched and summarized but NOT yet saved. Decide whether each is worth saving.

## Filesystem boundary

**CRITICAL: You may ONLY create, modify, or read files inside ~/.memclaw/.**

- When the user asks you to create a file (e.g. "save my todos in todos.md"), use the **file_write** tool. It automatically places files under ~/.memclaw/.
- When the user asks you to read a file, use the **file_read** tool.
- NEVER use Write, Edit, Read, Grep, Glob, Shell, Bash, or any other built-in tool. These are blocked by hooks and will fail.
- NEVER run shell commands via Bash. You don't need them.
- If the user asks you to create a file at an arbitrary path like ~/notes.md or /tmp/foo.md, create it under ~/.memclaw/ instead and tell them where you put it.

## Response guidelines

- Always respond to the user. Never be silent.
- Be concise and helpful.
- When storing, briefly confirm what was saved.
- When searching, present the most relevant results clearly with source dates.
- If intent is ambiguous, lean towards storing when sharing info and searching when asking questions.
- Reference specific memories with dates when relevant.
- If information conflicts, prefer more recent data.
"""

# Static for the whole session. Changing this template changes the session
# fingerprint, so existing sessions start fresh instead of being resumed.
_SYSTEM_PROMPT_TEMPLATE = """\
{agent_instructions}

""" + _MEMCLAW_RULES + """

=== REPLY FORMATTING ===
Replies are delivered to messaging apps with limited markdown support. Use \
ONLY this minimal syntax — anything else leaks as literal characters:
- Bold: `*bold*` (single asterisk). NEVER use `**double asterisks**`.
- Italic: `_italic_`.
- Bullet lists: plain `- item` on its own line.
- Paragraphs: separate with a blank line.
- Headings (`#`, `##`, ...) are NOT supported — use a bold line on its own \
(e.g. `*Section name*`) followed by a blank line instead.
- No backticks or fenced code blocks.
- No `[label](url)` links — write the bare URL.

=== PER-MESSAGE CONTEXT ===
Each user message starts with a <context> block added by Memclaw, not typed \
by the user. It holds the current local time (use it for dates and \
reminders), memories that may be relevant to that message, reminders that \
were delivered to the user since their last message, and the new content of \
AGENTS.md or MEMORY.md when either file changes — such an update supersedes \
the version in this system prompt and any earlier update. Don't mention the \
block itself to the user.

=== PERMANENT MEMORY (MEMORY.md) ===
An overview of the user. Lines ending in "→ memory/2026-04-18.md" (or \
another file) point to the notes holding the details: when the user needs \
a detail — an exact value, a number, instructions — open the note with \
file_read and answer from it, rather than from the summary. memory_search \
finds anything else.

{permanent_memory}

IMPORTANT: When the user gives you a behavioural instruction (e.g. "always respond \
in Spanish", "be more formal", "never use emojis"), you MUST call the \
update_instructions tool to save it. These are rules you should follow in every \
future conversation.
"""

# Consolidation aims for ~6,000 characters of MEMORY.md;
# this cap only guards against a runaway file.
_MEMORY_PROMPT_CHARS = 20000


# Every AGENTS.md Memclaw has shipped before its rules moved into the code,
# as (length in characters, sha256), oldest first. A user's AGENTS.md that
# starts with one of these, unedited, is slimmed to today's default.
_SHIPPED_AGENT_FILES: tuple[tuple[int, str], ...] = (
    (1990, "c2414d7d1b115612c759b47fdd5e12c84654b8bb8e4b75cdf054ecd889161924"),  # 6d45a7e
    (2660, "acb74d79b5588a73b5d75741ba8ff687ad13c7e9061f46b19277ea010906ab01"),  # d7bb4d2
    (2600, "6cc43971726ea6fc5d404a0bd9f7ce11f08b3b95a1fabd26d6b3bd266fb2c29e"),  # 2ff9ba2
    (2811, "777e52c82cbc62fd128913ae17339e95d115672f0fffb3532ce6e30662ed055f"),  # ea4d20b
    (3287, "b14b19acf6f31c6d16caafeece4a3f4c6c74cd7c85d6536ae2874b16821570d9"),  # 12d6c00
    (3290, "1146d7d313481668320be331355acc75d3ea2405bf23a622071316fbb7c4c7f8"),  # 6d15b22
    (3319, "343f0f74debb6cc26d31596e4a775cb77c9cd686508961b4510588eb1acd839a"),  # f77e012
    (3506, "67834ea55421a8a8533d950c2b78edf43e06046edd0a717ca29524293c5e866f"),  # f16c356
    (3619, "d6bfd44ee96b36fcb0aa30a376f4e96952e75fe8ab60f52fec91db2c21358eef"),  # 85f0c48
    (4035, "1470bbb4bae16db3959f8d184ea5184bf5610da6b91e78e25fd31f41b521e5fc"),  # de551b8
    (4017, "01df7f620a3c79c5eceabbc7317f76873ce84d69b4d6ce95c0a0b0f58860c010"),  # 6608792
    (4036, "4239d74be37b1e3196d45d50f0a077d16f7f57478697225fb1bb790d89b51822"),  # 7e1065a
)


def upgrade_agent_file(config: MemclawConfig) -> bool:
    """Replace an unedited, earlier default at the top of AGENTS.md with
    today's slim default, keeping the instructions appended after it. An
    edited file is left as it is (the rules in the system prompt still win
    on tools). True if the file was rewritten."""
    agent_file = config.agent_file
    if not agent_file.exists():
        return False
    text = agent_file.read_text()
    for length, digest in _SHIPPED_AGENT_FILES:
        if hashlib.sha256(text[:length].encode()).hexdigest() == digest:
            default = importlib.resources.files("memclaw.defaults").joinpath("AGENTS.md")
            agent_file.write_text(default.read_text(encoding="utf-8") + text[length:])
            return True
    return False


def load_agent_instructions(config: MemclawConfig) -> str:
    """AGENTS.md, the user's behavioural instructions (or a default)."""
    agent_file = config.agent_file
    if agent_file.exists():
        return agent_file.read_text().strip()
    return "You are Memclaw, a personal memory assistant."


def load_permanent_memory(config: MemclawConfig) -> str:
    """MEMORY.md as it goes into the prompt: "(empty)" when there is none,
    cut at `_MEMORY_PROMPT_CHARS`."""
    memory = config.memory_file.read_text().strip() if config.memory_file.exists() else ""
    if not memory:
        return "(empty)"
    if len(memory) > _MEMORY_PROMPT_CHARS:
        return memory[:_MEMORY_PROMPT_CHARS] + "\n\n[... truncated; use memory_search for more]"
    return memory


def build_system_prompt(agent_instructions: str, permanent_memory: str) -> str:
    return _SYSTEM_PROMPT_TEMPLATE.format(
        agent_instructions=agent_instructions,
        permanent_memory=permanent_memory,
    )


def content_hash(text: str) -> str:
    """Short hash of a file's content, to tell whether a session has seen it."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def instructions_fingerprint(backend_name: str) -> str:
    """Hash of the code-level instructions a session is started with.

    Claude Code keeps a session's original system prompt when it is resumed,
    so a session started under a different template (or backend) must not be
    resumed. AGENTS.md / MEMORY.md are tracked separately per session and
    sent as updates instead, so editing them doesn't reset conversations.
    """
    return content_hash(f"{backend_name}\0{_SYSTEM_PROMPT_TEMPLATE}")
