"""memclaw.backends.base.OneShotCalls: giving up on a call never interrupts its cleanup."""
from __future__ import annotations

import asyncio

import pytest

from memclaw.backends.base import OneShotCalls


class _Call:
    """A call that hangs, and needs a moment to clean up once cancelled."""

    def __init__(self):
        self.started, self.cleaned_up = asyncio.Event(), False

    async def run(self) -> str:
        try:
            self.started.set()
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.05)
            self.cleaned_up = True
        return "never"


@pytest.mark.asyncio
async def test_the_answer_and_the_error_reach_the_caller():
    async def answer():
        return "hi"

    async def fail():
        raise RuntimeError("quota")

    calls = OneShotCalls()
    assert await calls.run(answer()) == "hi"
    with pytest.raises(RuntimeError, match="quota"):
        await calls.run(fail())


@pytest.mark.asyncio
async def test_giving_up_twice_returns_at_once_and_does_not_interrupt_the_cleanup():
    calls, call = OneShotCalls(), _Call()
    caller = asyncio.create_task(calls.run(call.run()))
    await call.started.wait()
    caller.cancel()
    await asyncio.sleep(0.01)
    assert caller.cancelled() and not call.cleaned_up
    await calls.close()
    assert call.cleaned_up


@pytest.mark.asyncio
async def test_close_stops_a_running_call_once():
    calls, call = OneShotCalls(), _Call()
    caller = asyncio.create_task(calls.run(call.run()))
    await call.started.wait()
    closing = asyncio.create_task(calls.close())
    await asyncio.sleep(0.01)
    caller.cancel()  # its own cancel arrives while the call is already stopping
    await closing
    assert call.cleaned_up and caller.cancelled()


@pytest.mark.asyncio
async def test_no_call_starts_after_close():
    calls, call = OneShotCalls(), _Call()
    await calls.close()
    with pytest.raises(RuntimeError, match="shut down"):
        await calls.run(call.run())
    assert not call.started.is_set()
