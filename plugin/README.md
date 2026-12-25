# Memclaw plugin

Gives Claude Code, Codex and Cursor your [Memclaw](https://github.com/emanuilo/memclaw) memory in every session. It loads `MEMORY.md` and your recent notes when a session starts, connects `memclaw mcp` for search, reading and saving, and reminds the agent to save what matters. `MEMORY.md` and those notes go to the tool's AI provider every session.

It runs the `memclaw` command, so install that first:

```bash
uv tool install memclaw                                        # or, if installed: uv tool upgrade memclaw
claude plugin install memclaw --marketplace emanuilo/memclaw   # Claude Code
```

Codex and Cursor, setup, privacy and limits: [docs/mcp.md](https://github.com/emanuilo/memclaw/blob/main/docs/mcp.md).
