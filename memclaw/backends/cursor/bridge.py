"""The `cursor-sdk-bridge` process (a Node subprocess) that every chat's
agent runs on: launched lazily, relaunched when it dies, shut down with
the backend."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from ..base import OneShotCalls


async def drain_stderr(stream: asyncio.StreamReader) -> None:
    """Keep reading the bridge's stderr. The SDK only reads it until the
    bridge is up, and a long-lived bridge would block once the pipe fills.
    Read in chunks: readline() fails on a line over 64 KiB, which would end
    the drain."""
    while chunk := await stream.read(65536):
        logger.debug("cursor-sdk-bridge: {out}", out=chunk.decode(errors="replace").rstrip())


def bridge_failed(exc: BaseException) -> bool:
    """True when *exc* came from not reaching the bridge process at all
    (it crashed), rather than from the agent or Cursor's API. A timeout
    doesn't count: a slow run says nothing about the bridge, and dropping it
    would abort other chats' runs."""
    cause = exc.__cause__
    return isinstance(cause, httpx.RequestError) and not isinstance(cause, httpx.TimeoutException)


def _bridge_process(client: Any) -> asyncio.subprocess.Process | None:
    # The SDK keeps the subprocess it launched on a private attribute.
    return getattr(getattr(client, "_owned_bridge", None), "process", None)


class CursorBridge:
    """The one bridge client the whole Memclaw process shares."""

    def __init__(self, cwd: str) -> None:
        self._cwd = cwd
        self.client: Any = None  # launched lazily
        self.one_shots = OneShotCalls()  # the ones running on it
        self._lock = asyncio.Lock()
        self._launching: asyncio.Task | None = None
        self._background: set[asyncio.Task] = set()  # stderr drains

    async def launch(self) -> Any:
        from cursor_sdk import AsyncClient  # optional dependency (cursor-sdk)
        from cursor_sdk._vendor import resolve_bridge_path  # optional dependency (cursor-sdk)

        # Local agents are stored under a path derived from the bridge
        # process's working directory (not LocalAgentOptions.cwd), and
        # launch_bridge can't set it, so start the bridge through `sh` in
        # the memory dir. A restarted process then finds its agents again.
        Path(self._cwd).mkdir(parents=True, exist_ok=True)
        client = await AsyncClient.launch_bridge(
            ["/bin/sh", "-c", 'cd "$0" && exec "$@"', self._cwd, resolve_bridge_path()],
            workspace=self._cwd,
        )
        process = _bridge_process(client)
        if process is not None and process.stderr is not None:
            task = asyncio.create_task(drain_stderr(process.stderr))
            self._background.add(task)
            task.add_done_callback(self._background.discard)
        return client

    async def get(self) -> Any:
        async with self._lock:
            client = self.client
            if client is not None:
                process = _bridge_process(client)
                if process is not None and process.returncode is not None:
                    # The bridge died between calls: relaunch now rather than
                    # failing the next message (or /model) first.
                    logger.warning("Cursor SDK bridge exited ({rc}); relaunching", rc=process.returncode)
                    await self.drop(client)
            if self.client is None:
                self.client = await self._launched()
            return self.client

    async def _launched(self) -> Any:
        """A new bridge's client. A caller that gives up (a link summary's
        time limit) doesn't stop the launch, which would leave the process
        running with nobody to close it: the next caller picks it up."""
        if self._launching is None:
            self._launching = asyncio.create_task(self.launch())
            self._launching.add_done_callback(self._launch_ended)
        return await asyncio.shield(self._launching)

    def _launch_ended(self, launch: asyncio.Task) -> None:
        """Keep the new client, or after a failure let the next caller try
        again, also when nobody is waiting for this launch any more."""
        self._launching = None
        if not launch.cancelled() and launch.exception() is None:
            self.client = launch.result()

    async def close(self) -> None:
        """Shut the bridge down, also one that is still starting."""
        await self.one_shots.close()
        if self._launching is not None:
            try:
                await self.get()
            except Exception as exc:
                logger.exception("The Cursor SDK bridge failed to start: {exc}", exc=exc)
        if self.client is not None:
            await self.drop(self.client)

    async def drop(self, client: Any) -> None:
        """Shut *client*'s bridge down; the next call launches a new one."""
        if self.client is client:
            self.client = None
        try:
            await client.aclose()
        except Exception as exc:
            logger.exception("Error while closing the Cursor SDK bridge: {exc}", exc=exc)
