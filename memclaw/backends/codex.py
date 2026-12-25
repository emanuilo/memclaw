"""Consolidating memory with the user's installed `codex`, on its own login.

Not an agent backend: it only answers one-shot calls. With Claude,
`ClaudeAgentBackend` does the same, as it runs on the user's Claude login
when Memclaw has no credential of its own.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from ..config import process_environment

_TIMEOUT_S = 600

# Notes may hold text from anywhere, so the model gets no way to act on it:
# no shell, apps or web. Nor the user's config, plugins and hooks, which
# include Memclaw's own.
_LOCKED_DOWN = [
    "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
    "--sandbox", "read-only",
    "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
    "-c", "features.shell_tool=false", "-c", "features.apps=false",
    "-c", "features.plugins=false", "-c", "features.hooks=false",
]


class CodexOneShot:
    """One tool-free call per `codex exec` process."""

    async def run_one_shot(self, *, system_prompt: str, user_message: str) -> str:
        """The model's reply; raises RuntimeError if the call fails."""
        env = process_environment()
        env.pop("OPENAI_API_KEY", None)  # Memclaw's, for embeddings: not to pay for this
        with tempfile.TemporaryDirectory() as folder:
            reply = Path(folder) / "reply.md"
            process = await asyncio.create_subprocess_exec(
                "codex", "exec", *_LOCKED_DOWN, "--cd", folder, "--output-last-message", str(reply), "-",
                env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, errors = await asyncio.wait_for(
                    process.communicate(f"{system_prompt}\n\n{user_message}".encode()), _TIMEOUT_S,
                )
            finally:
                if process.returncode is None:  # timed out or cancelled
                    process.kill()
                    await process.wait()
            if process.returncode or not reply.exists():
                raise RuntimeError(f"codex exec failed: {errors.decode(errors='replace')[-500:]}")
            return reply.read_text()
