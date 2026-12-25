# Using your memory from other AI tools (MCP)

`memclaw mcp` gives another AI tool, such as Claude Code, Codex or Cursor, access to your Memclaw memory over [MCP](https://modelcontextprotocol.io). The tool starts the command itself and talks to it over stdin/stdout: there is no server to run and no open port, and the Memclaw bot doesn't have to be running.

> **Your notes may hold passwords, document numbers and other private data.** A connected tool can search and read **all** your notes, and what it reads goes to that tool's model provider. Text the tool comes across, such as a malicious file in a repository, could also trick it into looking up secrets or saving false notes, which can end up in `MEMORY.md`. Memclaw doesn't filter secrets. Connect only tools you trust, and keep their approval prompts on if that matters to you.

## Connect a tool

Set Memclaw up first (`memclaw configure`). The command uses the same vault and the `OPENAI_API_KEY` in `~/.memclaw/.env`, so the other tool's configuration needs no keys. If the tool runs with `OPENAI_BASE_URL` set, for example to an employer's proxy, embedding requests go there too; put your own value in `~/.memclaw/.env` to override it.

**Claude Code**

```bash
claude mcp add --scope user memclaw -- memclaw mcp
```

**Codex**

```bash
codex mcp add memclaw -- memclaw mcp
```

**Cursor** (`~/.cursor/mcp.json`) and most other tools:

```json
{
  "mcpServers": {
    "memclaw": { "command": "memclaw", "args": ["mcp"] }
  }
}
```

If a desktop app can't find `memclaw`, use the full path that `which memclaw` prints.

## What the tool can do

| Tool | What it does |
|------|--------------|
| `memory_search` | Searches your notes and says which note each result comes from |
| `memory_read` | Opens `MEMORY.md` or another Markdown note in the vault. Not `AGENTS.md`, `.env`, or anything else of Memclaw's own |
| `memory_save` | Adds an entry to today's note, tagged `via:` and the tool's name |

It can't change or delete existing notes, or reach your reminders, photos, PDFs or chats. The tag is the name the tool gives itself: it helps you trace an entry, but doesn't prove where it came from.

Saved entries are searchable right away. They reach `MEMORY.md` when the bot next consolidates; if you don't run the bot, run `memclaw consolidate` now and then (it needs a Claude or Cursor credential).

## Limit access

- **Search and read only:** `memclaw mcp --read-only` doesn't offer `memory_save`. It still updates the search index.
- **A separate vault:** `memclaw --memory-dir ~/work-memory mcp` uses another folder, so Memclaw gives the tool nothing from your main notes. A tool that can read your files or run commands can still open `~/.memclaw` itself.

As arguments in a JSON configuration: `["mcp", "--read-only"]` and `["--memory-dir", "/Users/you/work-memory", "mcp"]`.

## Memclaw on a server

If Memclaw runs [in Docker on a server](docker.md), let the tool start the command there over SSH. Nothing new is exposed; whoever can log in over SSH and use Docker has access.

```json
{
  "mcpServers": {
    "memclaw": {
      "command": "ssh",
      "args": ["you@your-server", "docker", "exec", "-i", "-u", "memclaw", "memclaw", "memclaw", "mcp"]
    }
  }
}
```

The SSH login must work without a prompt (use a key), and that user must be allowed to run `docker`. Keep `-u memclaw`: without it the command runs as root and can leave files the bot can't write to.
