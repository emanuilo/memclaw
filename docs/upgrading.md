# Upgrading

## How to upgrade

**Installed with uv:**

```bash
uv tool upgrade memclaw
```

This keeps the extras you installed with, such as `[cursor]`.

**Installed with pip or pipx:** `uv tool upgrade` doesn't see that copy. Uninstall it where you installed it, then install with uv:

```bash
pip uninstall memclaw     # or: pipx uninstall memclaw
uv tool install memclaw   # or: uv tool install "memclaw[cursor]"
which -a memclaw          # should print one path
```

If `which -a` still prints more than one path, the old copy is still installed; remove it before running `memclaw`.

## After 3.1

**Link summaries** are written by your agent backend instead of OpenAI: the text of the pages you link to now goes to Anthropic or Cursor, and counts toward that plan or API key. With Claude they run on Sonnet 5.6 at low effort (`CLAUDE_LINK_SUMMARY_MODEL` / `CLAUDE_LINK_SUMMARY_EFFORT` to change it); with Cursor, on the chat model.

**A custom agent backend's** `run_one_shot` now also gets `task`: `"consolidation"` or `"link_summary"`. Use it to pick a model. A `"link_summary"` message holds the text of a web page, so raise if you can't be sure the call has no tools; the link then has no summary.

## From 3.0 to 3.1

Stop the bot, back up `~/.memclaw/`, upgrade as described in [How to upgrade](#how-to-upgrade), then start the bot again. Don't leave a 3.0 bot running: any 3.1 command, even `memclaw status`, changes the database it is using. Your `.env`, memories and index carry over as they are.

**Slack: check `SLACK_ALLOWED_USERS` first.** If it's empty, the bot now answers nobody (it used to answer everyone). List the Slack user IDs that may use it, in `~/.memclaw/.env` or through `memclaw configure`. With Docker, set it in the compose `.env` and run `docker compose up -d`: a variable passed in from the environment, even an empty one, wins over `~/.memclaw/.env`. The bot warns at start when the list is empty. `SLACK_ALLOWED_CHANNELS` can stay empty: the allowed users can then use the bot in any channel and in DMs.

### What happens on the first start

- The photo registry table `platform_images` is renamed to `media` (photos and PDFs). Every row, id and file stays. This is one-way: an older Memclaw started on the same database won't see the stored photos (they're still in `media`).
- Memclaw's own rules (its tools, what to save, the file limits) now come with the app, so `~/.memclaw/AGENTS.md` only holds your persona and standing instructions. The old rules are taken out of it once: an unedited old default becomes today's, and in a file you edited only the sections still exactly as shipped go. The previous file is kept in `~/.memclaw/.history/`, and a `.agents-rules-moved` marker stops it from happening again.
- The agent's `image_search` / `image_send` tools are now `media_search` / `media_send` (they find and send photos and PDFs). `image_save` is unchanged. Old tool names left in your AGENTS.md are ignored in favour of the real tool list.
- Each chat starts a fresh conversation once (the system prompt changed). Memories are not affected.

### Going back to 3.0

Stop the bot and restore the `~/.memclaw/` copy you made before upgrading. That copy has nothing saved since then, so first set aside the newer daily notes (`memory/*.md`) and any files of your own, and put them back afterwards; reminders, photos and PDFs added on 3.1 are lost. Without a backup, 3.0 won't see your stored photos, and its agent runs without its rules until you put your old AGENTS.md back from `~/.memclaw/.history/AGENTS-<date>.md`.

### Library and custom backends

Nothing here affects the `memclaw` command or your `.env`. `MemclawConfig`'s settings moved into groups: `MemclawConfig(openai_api_key="k")` is now `MemclawConfig(openai=OpenAISettings(api_key="k"))`, and `config.slack_bot_token` is `config.slack.bot_token`, `config.mmr_lambda` is `config.memory.mmr_lambda`, and so on. The names that don't follow that pattern: `anthropic_api_key` is `claude.api_key`, `claude_code_oauth_token` is `claude.oauth_token`, `mcp_http_port` is `cursor.mcp_http_port`, and `allowed_user_ids` is `telegram.allowed_user_ids`. `embedding_dim` is gone. `memory_dir`, `agent_backend` and `platform` stay where they were. See [Using Memclaw as a Library](library.md).

The store, index and search moved into the `memclaw.memory` package: `from memclaw.store import MemoryStore`, `from memclaw.index import MemoryIndex` and `from memclaw.search import HybridSearch, SearchResult` are now `from memclaw.memory import MemoryStore, MemoryIndex, HybridSearch, SearchResult`. Saving, indexing and searching notes work as before. `HybridSearch.search_images` is now `search_media` (photos and PDFs), `MemoryIndex.openai` is Memclaw's own `OpenAIClient` instead of the SDK's client, and `MemoryStore.get_all_content`, `MemoryIndex.chunk_text`, `MemoryIndex.store_telegram_image` and `MemoryIndex.search_telegram_images` are gone.

A custom agent backend's `run_turn` now takes `run_turn(request, tool_executor)`, where `request` is a `memclaw.backends.TurnRequest` holding the fields that used to be keyword arguments (`system_prompt`, `context`, `user_message`, `session_key`, `resume_session_id`, ...). `wizard_setup` gets `config=` (the active `MemclawConfig`) instead of `memory_dir=`, and `run_one_shot` must raise when the call fails instead of returning the error as text. `ModelInfo` lives in `memclaw.backends.model_selection`.

The Claude and Cursor backends are packages now: `ClaudeAgentBackend` and `CursorAgentBackend` import from `memclaw.backends` (or `memclaw.backends.claude` / `memclaw.backends.cursor`) as before. Their internal modules moved inside: `memclaw.backends.claude_models` is `memclaw.backends.claude.models`, `memclaw.backends.cursor_hooks` is `memclaw.backends.cursor.hooks`, and `memclaw.backends.cursor_sdk_adapter` is `memclaw.backends.cursor.sdk_adapter`.

`memclaw.tools` is now a package. `TOOL_DEFINITIONS`, `ToolExecutor` and `describe_tool_call` import from it as before, but `ToolExecutor` takes one `ToolContext` holding what it used to take as arguments: `ToolExecutor(config, store, index, search, found_media, platform=..., scheduler=...)` is now `ToolExecutor(ToolContext(config, store, index, search, found_media, platform=..., scheduler=...))`, and the current chat is `executor.context.chat_id` (was `executor.chat_id`). The list of files to send, `found_images`, is now `found_media`.

`MemoryIndex.store_platform_image` / `search_platform_images` / `get_platform_images` are `index.media.store` / `.search` / `.get` (`MediaStore`).

Other modules that moved: `memclaw.bot.handlers` (`MessageHandlers`) is `memclaw.bot.telegram` (`TelegramBot`), `memclaw.bot.slack_handlers` (`SlackHandlers`) is `memclaw.bot.slack` (`SlackBot`), `memclaw.bot.whatsapp_handlers` is `memclaw.bot.whatsapp`, `memclaw.bot.link_processor` is `memclaw.bot.links`, `memclaw.prompts` is `memclaw.terminal_input`, `memclaw.memory_refs` is `memclaw.memory.refs`, and `memclaw.openai_health` is part of `memclaw.openai_client`.

The full list of changes is in the [v3.1.0 release notes](releases/v3.1.0.md).

## From 2.x to 3.0

Upgrade as described in [How to upgrade](#how-to-upgrade). If you installed 2.x with pip or pipx, follow the pip/pipx steps there.

No config changes are needed: your `.env`, memories and index carry over as they are. What's different:

- `MEMORY.md` becomes a short profile of you plus an index pointing to the daily notes that hold the details (credentials, documents, instructions). The first consolidation after upgrading restructures it; the previous version is kept in `~/.memclaw/.history/`.
- Consolidation runs after each day with notes, on Claude Opus 5.5 at medium effort (`CLAUDE_CONSOLIDATION_MODEL` / `CLAUDE_CONSOLIDATION_EFFORT` to change it). Chats default to `claude-sonnet-5-5`.
- Only consolidation writes `MEMORY.md`. `memclaw save --permanent` is gone; in the library, `MemoryStore.save()` no longer takes `permanent`, and `MemclawConfig` no longer takes `conversation_history_limit` / `conversation_history_window_minutes`.
- Each chat resumes its conversation after a restart (the first run after upgrading starts fresh). Memclaw no longer loads your `~/.claude` settings, plugins or MCP servers.

The full list of changes is in the [v3.0.0 release notes](https://github.com/emanuilo/memclaw/releases/tag/v3.0.0).
