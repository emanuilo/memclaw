# Memclaw plugin

Gives Claude Code and Codex your [Memclaw](https://github.com/emanuilo/memclaw) memory in every session. It loads `MEMORY.md` and your recent notes when a session starts, connects `memclaw mcp` for search, reading and saving, and asks the agent to save finished work and lasting facts about you. `MEMORY.md` and those notes go to the tool's AI provider every session.

It runs the `memclaw` command, so install that first:

```bash
uv tool install memclaw                                        # or, if installed: uv tool upgrade memclaw
claude plugin install memclaw --marketplace emanuilo/memclaw   # Claude Code
```

Codex, setup, privacy and limits: [docs/mcp.md](https://github.com/emanuilo/memclaw/blob/main/docs/mcp.md).
