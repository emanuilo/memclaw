# Your memory in Claude Code, Codex and other AI tools

The Memclaw plugin gives Claude Code and Codex your memory automatically. In every new session:

- **It knows you.** `MEMORY.md`, your overview, is in the agent's context, with your recent notes that aren't in it yet.
- **It can look things up and save.** The agent searches your notes, opens them, and can add to them: preferences, decisions, people, what a project is, and details of the project you're working on.
- **It keeps projects apart.** Details of a project are marked with its git repository, so all its worktrees and clones count as one, or with the folder if it isn't in a repository. A new session gets your personal notes and its own project's, not those of other projects; search still finds them all.
- **It doesn't forget to save.** After a turn of real work without a save, a short nudge tells the agent to save a project note when it thinks the task is done.
- **`MEMORY.md` stays current.** When a day with notes is over, the next session merges it into `MEMORY.md` in the background.

You don't need the Memclaw bot, the setup wizard or an API key.

> **What leaves your computer.** `MEMORY.md` and your recent notes go to the tool's AI provider **in every session**, and so does every note the agent opens. Recent notes are sent as written, including any password or document number you saved in the last days. Memclaw doesn't filter secrets. The agent also saves details of the project you're working on, without being asked, and every other tool that uses the same vault can find them. For work, or a provider you don't want to share this with, use [a separate vault](#a-separate-vault) or don't install the plugin.

## Install

You need macOS or Linux and [uv](https://docs.astral.sh/uv/getting-started/installation/). Install the plugin only in the tools you want to have your memory.

**1. Install Memclaw:**

```bash
uv tool install memclaw      # if you already have it: uv tool upgrade memclaw
```

**2. Add the plugin.**

Claude Code:

```bash
claude plugin install memclaw --marketplace emanuilo/memclaw
```

Codex (then start `codex`, open `/hooks` and trust Memclaw's hooks; without that, only search, reading and saving work):

```bash
codex plugin marketplace add emanuilo/memclaw
codex plugin add memclaw@memclaw
```

**3. Check it.** Start a new session and ask *"What do you remember about me?"* With a new vault the answer is "nothing yet": tell it something to remember, such as a preference.

If you connected `memclaw mcp` by hand before, remove that entry: the plugin includes it.

**Approvals.** Both tools ask before the agent uses Memclaw's tools. In Claude Code, choose "don't ask again" to let it save on its own. In Codex, add this to `~/.codex/config.toml`:

```toml
[plugins."memclaw@memclaw".mcp_servers.memclaw]
default_tools_approval_mode = "approve"
```

## How it works

**`MEMORY.md` in context.** It aims for about 6,000 characters. Claude Code takes at most 10,000 from a hook, so a longer file is cut there and the agent is told to open the rest. The recent notes have the same limit, newest first; your personal notes get half of it before the project's.

**The nudge after a turn.** A turn that did real work and saved no project note goes on for one more step: the agent decides whether the task is done, and saves a note if it is. You see the nudge in the session, and it costs at least one more request to the model. If it isn't done yet, the next turn that does any work gets one more nudge; if you only answer "thanks, that's all", ask for a note yourself. Nothing else asks the agent to save: anything else you mention, such as a preference, is saved if the agent thinks of it, or if you ask. Real work is three tool calls or more, or a job given to a subagent; looking up your notes doesn't count. The nudge comes at most once a turn, and never in `claude -p` or `codex exec`, where a script reads the last message.

**Projects.** When the agent saves, it says whether the note is about you or about the project. For a project, Memclaw adds the tag itself, from the folder the session was started in:

| The session's folder | Tag |
|---|---|
| In a git repository with a remote (`origin`, or the only one) | Its owner and name: `project:emanuilo/memclaw` |
| In a repository without a usable remote | The path of its main checkout: `project:~/Development/notes` |
| Not in a repository | Its path: `project:~/Development`, `project:~/.claude` |

A session gets the notes of exactly its own project: one in `~/Development` doesn't get those of the repositories or folders below it. If a repository gets its first remote, or a folder is moved or renamed, it becomes a new project: older notes are still found by search, and show again if you change their `project:` tag. Notes without a tag show in every session. An app that starts `memclaw mcp` in one fixed folder, such as your home folder, gives all its project notes that folder's tag. In `MEMORY.md`, each project gets one short line that points to its notes.

**Consolidation** runs `memclaw consolidate` on your existing plan: with your Claude login from Claude Code (or the Claude credential in `~/.memclaw/.env`), with your `codex` login from Codex (you need the `codex` command, not only the desktop app). API keys and API addresses in the tool's environment are ignored, since they may be a project's. The model gets the new notes and the current `MEMORY.md`, but no tools. Only Memclaw writes `MEMORY.md`, and a lock keeps the bot and the plugin from doing it at the same time. It runs at most once an hour; if `MEMORY.md` doesn't update, look in `~/.memclaw/.coding-tools/consolidation.log`.

**Search** works by keyword without an API key: it finds the words you type, not synonyms or other languages. For search by meaning, put an [OpenAI API key](https://platform.openai.com/api-keys) in `~/.memclaw/.env` as `OPENAI_API_KEY=sk-...`; existing notes are upgraded at the next search. That sends the text of your notes to OpenAI. If the file has no key, an `OPENAI_API_KEY` in the tool's environment is used; write an empty `OPENAI_API_KEY=` in the file to prevent that. If the tool runs with `OPENAI_BASE_URL` set, for example to an employer's proxy, embedding requests go there too; set your own value in the file to override it.

## What the agent can do

| Tool | What it does |
|------|--------------|
| `memory_search` | Searches your notes and says which note each result comes from |
| `memory_read` | Opens `MEMORY.md` or another Markdown note in the vault. Not `AGENTS.md`, `.env`, or anything else of Memclaw's own |
| `memory_save` | Adds an entry to today's note, tagged `via:` and the tool's name, and `project:` with the repository or folder if it's about the project |

It can't edit or delete notes, write `MEMORY.md`, or reach your reminders, photos, PDFs or chats. The tag is the name the tool gives itself: it helps you trace an entry, but doesn't prove where it came from.

> A connected agent can search and read **all** your notes. Text it comes across, such as a malicious file in a repository, could trick it into looking up secrets or saving false notes, which can end up in `MEMORY.md` and so in every later session. Connect only tools you trust, and keep their approval prompts on if that matters to you.

## A separate vault

Set `MEMCLAW_MEMORY_DIR` in the environment the tool starts in, and the plugin uses that folder instead of `~/.memclaw`:

```bash
export MEMCLAW_MEMORY_DIR=~/work-memory
```

Memclaw then gives the tool nothing from your main notes. A tool that can read your files or run commands can still open `~/.memclaw` itself. API keys are still read from `~/.memclaw/.env`.

## Without the plugin

Any tool that supports [MCP](https://modelcontextprotocol.io) can use `memclaw mcp` for search, reading and saving, without the automatic part. The tool starts the command itself and talks to it over stdin/stdout: there is no server to run and no open port.

```bash
claude mcp add --scope user memclaw -- memclaw mcp    # Claude Code
codex mcp add memclaw -- memclaw mcp                  # Codex
```

Most other tools take this in their MCP settings:

```json
{
  "mcpServers": {
    "memclaw": { "command": "memclaw", "args": ["mcp"] }
  }
}
```

If a desktop app can't find `memclaw`, use the full path that `which memclaw` prints.

- **Search and read only:** `memclaw mcp --read-only` doesn't offer `memory_save`. It still updates the search index. In JSON: `["mcp", "--read-only"]`.
- **Another vault:** `memclaw --memory-dir ~/work-memory mcp`. In JSON: `["--memory-dir", "/Users/you/work-memory", "mcp"]`.

## Memclaw on a server

If Memclaw runs [in Docker on a server](docker.md), let the tool start `memclaw mcp` there over SSH. Nothing new is exposed; whoever can log in over SSH and use Docker has access. Notes saved this way have no project tag, because the server doesn't see your folder; `-w /` keeps the container's own folder out of the tags. The plugin works only with a vault on the same computer.

```json
{
  "mcpServers": {
    "memclaw": {
      "command": "ssh",
      "args": ["you@your-server", "docker", "exec", "-i", "-w", "/", "-u", "memclaw", "memclaw", "memclaw", "mcp"]
    }
  }
}
```

The SSH login must work without a prompt (use a key), and that user must be allowed to run `docker`. Keep `-u memclaw`: without it the command runs as root and can leave files the bot can't write to.
