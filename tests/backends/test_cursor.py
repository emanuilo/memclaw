"""Tests for the Cursor SDK backend."""

from __future__ import annotations

import asyncio
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx
import pytest
from cursor_sdk import (
    HttpMcpServerConfig,
    ModelParameterDefinition,
    ModelParameterDefinitionValue,
    SDKModel,
)

from memclaw.backends.base import TurnRequest, TurnResult
from memclaw.backends import REGISTRY, get_backend_class
from memclaw.backends.cursor import CursorAgentBackend
from memclaw.backends.cursor.agents import (
    ChatAgent,
    agent_options,
    build_combined_prompt,
    build_user_message,
)
from memclaw.backends.cursor.sdk_adapter import (
    RunUsageTracker,
    accumulate_usage,
    assistant_message_text,
    collect_run_result,
    normalize_tool_call,
    parse_cursor_usage,
    record_interaction_usage,
)
from memclaw.backends.mcp_bridge import HttpMcpServer
from memclaw.backends.cursor.hooks import cursor_hooks_installed, ensure_cursor_hooks
from memclaw.config import ClaudeSettings, CursorSettings, MemclawConfig, OpenAISettings


@pytest.fixture(autouse=True)
def _isolate_credentials(monkeypatch):
    """Prevent shell env from leaking into MemclawConfig."""
    for name in ("CURSOR_API_KEY", "CURSOR_MODEL", "CURSOR_EFFORT"):
        monkeypatch.delenv(name, raising=False)


def _make_config(
    tmp_path: Path,
    *,
    cursor_api_key: str = "",
    cursor_model: str = "",
    cursor_effort: str = "",
) -> MemclawConfig:
    return MemclawConfig(
        memory_dir=tmp_path / "m",
        openai=OpenAISettings(api_key="test-openai-key"),
        claude=ClaudeSettings(api_key="test-anthropic-key"),
        cursor=CursorSettings(api_key=cursor_api_key, model=cursor_model, effort=cursor_effort),
    )


class TestRegistry:
    def test_both_backends_registered(self):
        assert "cursor" in REGISTRY
        assert "claude" in REGISTRY
        assert REGISTRY["cursor"] is CursorAgentBackend

    def test_get_backend_class_by_name(self):
        assert get_backend_class("cursor") is CursorAgentBackend

    def test_get_backend_class_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown agent backend"):
            get_backend_class("nonexistent")


class TestCursorAgentBackendConfig:
    def test_is_configured_false_without_key(self, tmp_path):
        cfg = _make_config(tmp_path)
        assert CursorAgentBackend.is_configured(cfg) is False

    def test_is_configured_true_with_key(self, tmp_path):
        cfg = _make_config(tmp_path, cursor_api_key="crsr_test_key")
        assert CursorAgentBackend.is_configured(cfg) is True

    def test_configuration_help_mentions_env(self):
        help_text = CursorAgentBackend.configuration_help()
        assert "CURSOR_API_KEY" in help_text
        assert "AGENT_BACKEND=cursor" in help_text

    def test_init_reads_config(self, tmp_path):
        cfg = _make_config(
            tmp_path,
            cursor_api_key="crsr_test_key",
            cursor_model="composer-2.5",
        )
        backend = CursorAgentBackend(cfg)
        assert backend._api_key == "crsr_test_key"
        assert backend._model == "composer-2.5"
        assert backend._cwd == str(cfg.memory_dir)
        assert os.environ["MEMCLAW_MEMORY_DIR"] == str(cfg.memory_dir)
        assert backend.bills_per_token is True
        assert cursor_hooks_installed(cfg.memory_dir) is False

    def test_status_rows_show_the_model(self, tmp_path):
        cfg = _make_config(tmp_path, cursor_model="composer-3")
        assert CursorAgentBackend.status_rows(cfg) == [
            ("Model", "composer-3"), ("Effort", "default"),
        ]

    def test_status_rows_show_the_effort(self, tmp_path):
        cfg = _make_config(tmp_path, cursor_effort="high")
        assert ("Effort", "high") in CursorAgentBackend.status_rows(cfg)

    def test_status_rows_fall_back_to_default_model(self, tmp_path):
        rows = CursorAgentBackend.status_rows(_make_config(tmp_path))
        assert rows[0] == ("Model", "composer-2.5")


class TestPromptBuilding:
    def test_agent_options_loads_project_setting_sources(self):
        options = agent_options(
            api_key="test",
            cwd="/tmp/memclaw",
            model="composer-2.5",
        )
        assert options.local.setting_sources == ["project"]

    def test_normalize_tool_call_unwraps_mcp_wrapper(self):
        name, args = normalize_tool_call(
            "mcp",
            {
                "providerIdentifier": "memclaw",
                "toolName": "memory_save",
                "args": {"content": "hello"},
            },
        )
        assert name == "memory_save"
        assert args == {"content": "hello"}

    def test_normalize_tool_call_strips_memclaw_prefix(self):
        name, args = normalize_tool_call("memclaw_file_write", {"file_path": "x.md"})
        assert name == "file_write"
        assert args == {"file_path": "x.md"}

    def test_combined_prompt_includes_system_and_user(self):
        prompt = build_combined_prompt(
            system_prompt="You are Memclaw.",
            user_message="Hello",
        )
        assert "You are Memclaw." in prompt
        assert "Hello" in prompt
        assert "---" in prompt

    def test_follow_up_message_has_no_system_prompt(self):
        message = build_user_message(
            system_prompt="", context="<context>c</context>", user_message="Hi",
        )
        assert message == "<context>c</context>\n\nHi"

    def test_image_uses_sdk_image(self):
        message = build_user_message(
            system_prompt="Sys",
            user_message="Look at this",
            image_b64="abc123",
            image_media_type="image/png",
        )
        assert message.text == build_combined_prompt(
            system_prompt="Sys",
            user_message="Look at this",
        )
        assert len(message.images) == 1
        assert message.images[0].mime_type == "image/png"


class TestCollectRunResult:
    def test_assistant_message_text_concatenates_blocks(self):
        message = SimpleNamespace(
            message=SimpleNamespace(
                content=[
                    SimpleNamespace(type="text", text="Here's a motivational video for "),
                    SimpleNamespace(type="text", text="you."),
                ],
            ),
        )
        assert assistant_message_text(message) == "Here's a motivational video for you."

    def test_parse_cursor_usage_accepts_snake_and_camel_case(self):
        parsed = parse_cursor_usage(
            {
                "inputTokens": 120,
                "output_tokens": 45,
                "cacheReadTokens": 10,
                "cacheWriteTokens": 5,
                "totalCostUsd": 0.0123,
            }
        )
        assert parsed["input_tokens"] == 120
        assert parsed["output_tokens"] == 45
        assert parsed["cache_read_tokens"] == 10
        assert parsed["cache_creation_tokens"] == 5
        assert parsed["cost_usd"] == pytest.approx(0.0123)

    def test_accumulate_usage_sums_multiple_turns(self):
        totals: dict[str, int | float | None] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
            "cost_usd": None,
        }
        accumulate_usage(totals, {"input_tokens": 100, "output_tokens": 20})
        accumulate_usage(totals, {"input_tokens": 50, "output_tokens": 10, "total_cost_usd": 0.01})
        assert totals["input_tokens"] == 150
        assert totals["output_tokens"] == 30
        assert totals["cost_usd"] == pytest.approx(0.01)

    @pytest.mark.asyncio
    async def test_collect_run_result_prefers_longer_wait_text(self):
        async def _events():
            yield SimpleNamespace(
                sdk_message=SimpleNamespace(
                    type="assistant",
                    message=SimpleNamespace(
                        content=[SimpleNamespace(type="text", text="you.")],
                    ),
                ),
                interaction_update=None,
                result=None,
            )

        mock_run = AsyncMock()
        mock_run.events = MagicMock(return_value=_events())
        mock_run.wait = AsyncMock(
            return_value=SimpleNamespace(
                result="Here's your motivational video: youtube.com/watch?v=abc",
                num_turns=1,
            ),
        )

        result = await collect_run_result(mock_run, max_turns=10)
        assert "motivational video" in result.text
        assert result.text != "you."

    @pytest.mark.asyncio
    async def test_collect_run_result_reports_each_tool_call_once(self):
        def _call(call_id, status, name, args):
            return SimpleNamespace(
                sdk_message=SimpleNamespace(
                    type="tool_call", status=status, name=name, args=args, call_id=call_id,
                ),
            )

        async def _events():
            yield _call("1", "running", "mcp", {"toolName": "memory_search",
                                                "args": {"query": "dog"}})
            yield _call("1", "running", "mcp", {"toolName": "memory_search",
                                                "args": {"query": "dog"}})
            yield _call("1", "completed", "mcp", {"toolName": "memory_search"})
            yield _call("2", "running", "memclaw_memory_save", {"content": "x"})

        mock_run = AsyncMock()
        mock_run.events = MagicMock(return_value=_events())
        mock_run.wait = AsyncMock(return_value=SimpleNamespace(result="ok", num_turns=1))
        steps = []

        async def on_tool(step):
            steps.append(step)

        await collect_run_result(mock_run, max_turns=10, on_tool=on_tool)
        assert [(s.index, s.name, s.summary) for s in steps] == [
            (1, "memory_search", "Searching memories: dog"),
            (2, "memory_save", "Saving to memory"),
        ]

    @pytest.mark.asyncio
    async def test_collect_run_result_reads_turn_ended_usage(self):
        tracker = RunUsageTracker()
        tracker.on_delta(
            SimpleNamespace(
                type="turn-ended",
                usage={"input_tokens": 100, "output_tokens": 50},
            )
        )

        mock_run = AsyncMock()
        mock_run.events = MagicMock(return_value=_empty_events())
        mock_run.wait = AsyncMock(return_value=SimpleNamespace(result="done", num_turns=1))

        result = await collect_run_result(
            mock_run,
            max_turns=10,
            usage_tracker=tracker,
        )
        assert result.input_tokens == 100
        assert result.output_tokens == 50
        assert result.num_turns == 1

    @staticmethod
    def _run(events, wait):
        async def _events():
            for event in events:
                yield event

        run = AsyncMock()
        run.events = MagicMock(return_value=_events())
        run.wait = AsyncMock(return_value=wait)
        return run

    @staticmethod
    def _logs():
        from loguru import logger

        lines: list[str] = []
        sink = logger.add(lambda m: lines.append(f"{m.record['level'].name} {m.record['message']}"))
        return lines, sink

    @pytest.mark.asyncio
    async def test_collect_run_result_logs_and_counts(self):
        from loguru import logger

        def _msg(**kw):
            return SimpleNamespace(sdk_message=SimpleNamespace(**kw))

        def _assistant(text):
            return _msg(type="assistant", message=SimpleNamespace(
                content=[SimpleNamespace(type="text", text=text)],
            ))

        events = [
            SimpleNamespace(sdk_message=None),
            _assistant("A long first answer"),
            _msg(type="tool_call", status="running", name="memclaw_file_read",
                 args={"file_path": "x" * 400}, call_id="c1"),
            _msg(type="tool_call", status="error", name="memclaw_file_read",
                 args=None, call_id="c1", result={"why": "nope"}),
            _msg(type="tool_call", status="running", name="Shell", args=None, call_id=""),
            _msg(type="tool_call", status="weird", name="memclaw_x", args=None, call_id="c3"),
            _msg(type="tool_call", status="completed", name="memclaw_y", args={}, call_id="c4",
                 result=None),
            _assistant(""),
            _msg(type="other"),
        ]
        tracker = RunUsageTracker()
        for _ in range(3):
            tracker.on_delta(SimpleNamespace(type="turn-ended", usage={"output_tokens": 1}))
        lines, sink = self._logs()
        try:
            result = await collect_run_result(
                self._run(events, SimpleNamespace(result="short", num_turns=2)),
                max_turns=2, usage_tracker=tracker,
            )
        finally:
            logger.remove(sink)
        assert result.text == "A long first answer"
        assert result.num_turns == 3
        assert result.output_tokens == 3
        assert lines == [
            "INFO Tool call: file_read(" + ('{"file_path": "' + "x" * 400)[:300] + "...)",
            'WARNING Tool file_read failed: {"why": "nope"}',
            "INFO Tool call: Shell({})",
            "WARNING Tool x unexpected status 'weird'",
            "INFO Tool y completed: (ok)",
            "WARNING Tool Shell started but never completed (call_id=Shell). "
            "It may have been blocked by a Cursor hook or failed before MCP execution.",
            "WARNING Cursor SDK reported 3 turns (Memclaw max_turns=2); "
            "the SDK does not expose a turn cap — tighten prompts or hooks if needed.",
        ]

    @pytest.mark.asyncio
    async def test_collect_run_result_falls_back_to_wait_text(self):
        result = await collect_run_result(
            self._run([], SimpleNamespace(result="", num_turns=0)), max_turns=10,
        )
        assert (result.text, result.num_turns) == ("", 1)
        result = await collect_run_result(
            self._run([], SimpleNamespace(output="from wait", num_turns=4)), max_turns=10,
        )
        assert (result.text, result.num_turns) == ("from wait", 4)

    def test_record_interaction_usage_falls_back_to_token_delta(self):
        totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
            "token_delta_sum": 0,
            "cost_usd": None,
            "turn_count": 0,
        }
        record_interaction_usage(totals, SimpleNamespace(type="token-delta", tokens=42))
        tracker = RunUsageTracker()
        tracker.totals = totals
        result = TurnResult(text="hi")
        tracker.apply_to_result(result)
        assert result.output_tokens == 42


_MCP = HttpMcpServerConfig(url="http://127.0.0.1:8765/mcp", type="http")


def _make_run(reply: str = "Turn response", num_turns: int = 1):
    run = AsyncMock()
    run.events = MagicMock(return_value=_empty_events())
    run.wait = AsyncMock(return_value=SimpleNamespace(result=reply, num_turns=num_turns))
    return run


def _make_agent(agent_id: str = "agent-1", replies=None):
    """A mock AsyncAgent that records each sent message."""
    agent = MagicMock()
    agent.agent_id = agent_id
    agent.sent = []
    replies = iter(replies or ["Turn response"] * 10)

    async def _send(message, options):
        agent.sent.append((message, options))
        return _make_run(next(replies))

    agent.send = AsyncMock(side_effect=_send)
    agent.close = AsyncMock()
    return agent


def _make_client(*, create=None, resume=None, process=None):
    client = MagicMock()
    client._owned_bridge = MagicMock(process=process) if process else None
    client.agents.create = AsyncMock(side_effect=create or [_make_agent()])
    client.agents.resume = AsyncMock(side_effect=resume or [])
    client.models.list = AsyncMock(return_value=[])
    client.aclose = AsyncMock()
    return client


@contextmanager
def _patched(backend, *clients):
    """Run *backend* against mock bridge clients (one per launch) and a stub MCP server."""
    with patch.object(
        backend._bridge, "launch", new_callable=AsyncMock, side_effect=list(clients),
    ) as launch, patch.object(
        backend, "_ensure_mcp_server", new_callable=AsyncMock
    ), patch.object(
        HttpMcpServer, "config", new_callable=PropertyMock, return_value=_MCP
    ):
        yield launch


async def _turn(backend, text="User", *, key="cli", resume=None, context="<context>ctx</context>"):
    return await backend.run_turn(
        TurnRequest(
            system_prompt="System", context=context, user_message=text,
            session_key=key, resume_session_id=resume,
        ),
        MagicMock(),
    )


def _backend(tmp_path, **kwargs) -> CursorAgentBackend:
    return CursorAgentBackend(_make_config(tmp_path, cursor_api_key="crsr_test_key", **kwargs))


def _sdk_model(model_id, *, effort_values=()):
    params = ()
    if effort_values:
        params = (ModelParameterDefinition(
            id="reasoning",
            values=tuple(ModelParameterDefinitionValue(value=v) for v in effort_values),
        ),)
    return SDKModel(id=model_id, display_name=model_id.title(), parameters=params)


class TestCursorAgentBackendRuns:
    @pytest.mark.asyncio
    async def test_run_one_shot(self, tmp_path):
        backend = _backend(tmp_path)
        client = _make_client()

        with _patched(backend, client), patch(
            "cursor_sdk.AsyncAgent.prompt", new_callable=AsyncMock
        ) as mock_prompt:
            mock_prompt.return_value = SimpleNamespace(result="Hello from Cursor", status="finished")
            text = await backend.run_one_shot(task="consolidation", system_prompt="System", user_message="User")

        assert text == "Hello from Cursor"
        mock_prompt.assert_awaited_once()
        call_prompt = mock_prompt.await_args.args[0]
        assert "System" in call_prompt
        assert "User" in call_prompt
        assert mock_prompt.await_args.kwargs["client"] is client

    @pytest.mark.asyncio
    async def test_run_one_shot_empty_result_raises(self, tmp_path):
        backend = _backend(tmp_path)
        client = _make_client()

        with _patched(backend, client), patch(
            "cursor_sdk.AsyncAgent.prompt", new_callable=AsyncMock
        ) as mock_prompt:
            mock_prompt.return_value = SimpleNamespace(result="", status="finished")
            with pytest.raises(RuntimeError, match="no text"):
                await backend.run_one_shot(task="consolidation", system_prompt="S", user_message="U")

    @pytest.mark.asyncio
    async def test_link_summary_runs_on_the_chat_model_once_the_hooks_are_ready(self, tmp_path):
        backend = _backend(tmp_path, cursor_model="composer-3")
        ensure_cursor_hooks(backend.config.memory_dir)
        with _patched(backend, _make_client()), patch(
            "cursor_sdk.AsyncAgent.prompt", new_callable=AsyncMock
        ) as mock_prompt:
            mock_prompt.return_value = SimpleNamespace(result="A post.", status="finished")
            assert await backend.run_one_shot(
                task="link_summary", system_prompt="S", user_message="page") == "A post."
        options = mock_prompt.await_args.args[1]
        assert options.model.id == "composer-3"
        assert not options.mcp_servers

    @pytest.mark.asyncio
    @pytest.mark.parametrize("missing", ["all", "hooks.json", "hooks/hook_policy.json"])
    async def test_link_summary_is_refused_without_the_hooks(self, tmp_path, missing):
        """Cursor's built-in tools are blocked only by the hooks, so the page
        text never reaches a model that could still use them."""
        backend = _backend(tmp_path)
        if missing != "all":
            ensure_cursor_hooks(backend.config.memory_dir)
            (backend.config.memory_dir / ".cursor" / missing).unlink()
        with _patched(backend, _make_client()) as launch, patch(
            "cursor_sdk.AsyncAgent.prompt", new_callable=AsyncMock
        ) as mock_prompt:
            with pytest.raises(RuntimeError, match="hooks are not ready"):
                await backend.run_one_shot(task="link_summary", system_prompt="S", user_message="page")
        launch.assert_not_awaited()
        mock_prompt.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["error", "cancelled", "expired"])
    async def test_a_run_that_did_not_finish_raises(self, tmp_path, status):
        """Its text is an error or half an answer, never a result."""
        backend = _backend(tmp_path)
        with _patched(backend, _make_client()), patch(
            "cursor_sdk.AsyncAgent.prompt", new_callable=AsyncMock,
            return_value=SimpleNamespace(result="Usage limit reached", status=status),
        ):
            with pytest.raises(RuntimeError, match=status):
                await backend.run_one_shot(task="consolidation", system_prompt="S", user_message="U")

    @pytest.mark.asyncio
    async def test_run_one_shot_missing_key_raises(self, tmp_path):
        backend = CursorAgentBackend(_make_config(tmp_path))
        with pytest.raises(RuntimeError, match="CURSOR_API_KEY"):
            await backend.run_one_shot(task="consolidation", system_prompt="S", user_message="U")

    @pytest.mark.asyncio
    async def test_launch_runs_bridge_in_memory_dir(self, tmp_path):
        """The agent store path follows the bridge's cwd, so it must be fixed."""
        backend = _backend(tmp_path)
        with patch(
            "cursor_sdk.AsyncClient.launch_bridge", new_callable=AsyncMock,
            return_value=MagicMock(_owned_bridge=None),
        ) as launch:
            await backend._bridge.launch()
        argv = launch.await_args.args[0]
        assert argv[:2] == ["/bin/sh", "-c"]
        assert argv[3] == backend._cwd
        assert launch.await_args.kwargs["workspace"] == backend._cwd

    @pytest.mark.asyncio
    async def test_run_turn(self, tmp_path):
        backend = _backend(tmp_path)
        agent = _make_agent(replies=["Turn response"])
        client = _make_client(create=[agent])

        with _patched(backend, client):
            result = await _turn(backend)

        assert result.text == "Turn response"
        assert result.session_id == "agent-1"
        assert result.cost_usd is None
        create_options = client.agents.create.await_args.args[0]
        assert create_options.mcp_servers == {"memclaw": _MCP}
        assert create_options.model.id == "composer-2.5"
        _, send_options = agent.sent[0]
        assert send_options.on_delta is not None
        assert send_options.mcp_servers == {"memclaw": _MCP}
        assert send_options.model.id == "composer-2.5"
        assert send_options.local is None
        agent.close.assert_not_awaited()  # kept open for the next turn

    @pytest.mark.asyncio
    async def test_agent_is_reused_and_system_prompt_only_sent_first(self, tmp_path):
        backend = _backend(tmp_path)
        agent = _make_agent(replies=["First", "Second"])
        client = _make_client(create=[agent])

        with _patched(backend, client) as launch:
            first = await _turn(backend, "My name is Ana")
            second = await _turn(backend, "What's my name?", resume=first.session_id)

        launch.assert_awaited_once()  # one bridge for the process
        client.agents.create.assert_awaited_once()
        client.agents.resume.assert_not_awaited()
        assert second.session_id == "agent-1"
        first_msg, second_msg = agent.sent[0][0], agent.sent[1][0]
        assert first_msg.startswith("System")
        assert "<context>ctx</context>" in first_msg and "My name is Ana" in first_msg
        assert "System" not in second_msg
        assert second_msg == "<context>ctx</context>\n\nWhat's my name?"

    @pytest.mark.asyncio
    async def test_sessions_are_separate_per_key(self, tmp_path):
        backend = _backend(tmp_path)
        a, b = _make_agent("agent-a"), _make_agent("agent-b")
        client = _make_client(create=[a, b])

        with _patched(backend, client):
            ra = await _turn(backend, key="chat-a")
            rb = await _turn(backend, key="chat-b")

        assert (ra.session_id, rb.session_id) == ("agent-a", "agent-b")

    @pytest.mark.asyncio
    async def test_resume_passes_model_and_forces_first_send(self, tmp_path):
        backend = _backend(tmp_path, cursor_model="gpt-6")
        agent = _make_agent("agent-old", replies=["One", "Two"])
        client = _make_client(resume=[agent])

        with _patched(backend, client):
            result = await _turn(backend, resume="agent-old")
            await _turn(backend, resume="agent-old")

        client.agents.create.assert_not_awaited()
        agent_id, options = client.agents.resume.await_args.args
        assert agent_id == "agent-old"
        assert options.model.id == "gpt-6"
        assert options.mcp_servers == {"memclaw": _MCP}
        assert options.local.cwd == backend._cwd
        assert result.session_id == "agent-old"
        # No system prompt for a resumed agent; it already has one.
        assert "System" not in agent.sent[0][0]
        assert agent.sent[0][1].local.force is True
        assert agent.sent[1][1].local is None

    @pytest.mark.asyncio
    async def test_resume_failure_starts_fresh_agent(self, tmp_path):
        import cursor_sdk

        # The SDK's "no such agent" error: UnknownAgentError up to 0.1.4,
        # AgentNotFoundError later. Both are CursorAgentErrors.
        not_found = getattr(cursor_sdk, "AgentNotFoundError", None) or cursor_sdk.UnknownAgentError
        backend = _backend(tmp_path)
        fresh = _make_agent("agent-new")
        client = _make_client(
            resume=[not_found("Agent agent-gone not found")], create=[fresh],
        )

        with _patched(backend, client):
            result = await _turn(backend, resume="agent-gone")

        assert result.session_id == "agent-new"
        assert fresh.sent[0][0].startswith("System")

    @pytest.mark.asyncio
    async def test_failed_turn_drops_agent_and_resumes_next_time(self, tmp_path):
        from cursor_sdk import CursorSDKError

        backend = _backend(tmp_path)
        broken = _make_agent("agent-1")
        broken.send = AsyncMock(side_effect=CursorSDKError("boom"))
        again = _make_agent("agent-1")
        client = _make_client(create=[broken], resume=[again])

        with _patched(backend, client) as launch:
            with pytest.raises(RuntimeError, match="Cursor SDK error: boom"):
                await _turn(backend)
            broken.close.assert_awaited_once()
            result = await _turn(backend, resume="agent-1")

        assert result.session_id == "agent-1"
        launch.assert_awaited_once()  # the bridge itself was fine
        client.aclose.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dead_bridge_is_relaunched(self, tmp_path):
        import httpx
        from cursor_sdk import NetworkError

        backend = _backend(tmp_path)
        dead = _make_agent("agent-1")
        err = NetworkError("connection refused")
        err.__cause__ = httpx.ConnectError("refused")
        dead.send = AsyncMock(side_effect=err)
        old_client = _make_client(create=[dead])
        new_client = _make_client(resume=[_make_agent("agent-1")])

        with _patched(backend, old_client, new_client) as launch:
            with pytest.raises(RuntimeError):
                await _turn(backend)
            await _turn(backend, resume="agent-1")

        assert launch.await_count == 2
        old_client.aclose.assert_awaited_once()
        new_client.agents.resume.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reset_session_closes_agent(self, tmp_path):
        backend = _backend(tmp_path)
        first, second = _make_agent("agent-1"), _make_agent("agent-2")
        client = _make_client(create=[first, second])

        with _patched(backend, client):
            await _turn(backend)
            await backend.reset_session("cli")
            result = await _turn(backend)  # agent.py passes no resume id after /new

        first.close.assert_awaited_once()
        assert result.session_id == "agent-2"
        assert second.sent[0][0].startswith("System")

    @pytest.mark.asyncio
    async def test_reset_unknown_session_is_noop(self, tmp_path):
        await _backend(tmp_path).reset_session("nope")

    @pytest.mark.asyncio
    async def test_shutdown_closes_agents_and_bridge(self, tmp_path):
        backend = _backend(tmp_path)
        agent = _make_agent()
        client = _make_client(create=[agent])

        with _patched(backend, client), patch.object(
            backend._mcp_server, "stop", new_callable=AsyncMock
        ) as stop_mcp:
            await _turn(backend)
            await backend.on_agent_shutdown()

        agent.close.assert_awaited_once()
        client.aclose.assert_awaited_once()
        stop_mcp.assert_awaited_once()
        assert backend._bridge.client is None

    @pytest.mark.asyncio
    async def test_run_turn_applies_cost_fallback(self, tmp_path):
        backend = _backend(tmp_path)
        agent = _make_agent()

        async def _send(message, options):
            options.on_delta(
                SimpleNamespace(
                    type="turn-ended",
                    usage={
                        "inputTokens": 1000,
                        "outputTokens": 500,
                        "cacheReadTokens": 200,
                        "cacheWriteTokens": 50,
                    },
                )
            )
            return _make_run()

        agent.send = AsyncMock(side_effect=_send)
        client = _make_client(create=[agent])

        with _patched(backend, client):
            result = await _turn(backend)

        assert result.input_tokens == 1000
        assert result.output_tokens == 500
        assert result.cache_read_tokens == 200
        assert result.cache_creation_tokens == 50
        assert result.cost_usd is not None
        assert result.cost_usd > 0

    @pytest.mark.asyncio
    async def test_run_turn_without_mcp_server_raises(self, tmp_path):
        backend = _backend(tmp_path)

        with patch.object(backend, "_ensure_mcp_server", new_callable=AsyncMock), patch.object(
            HttpMcpServer, "config", new_callable=PropertyMock, return_value=None
        ):
            with pytest.raises(RuntimeError, match="MCP server failed to start"):
                await _turn(backend)

    @pytest.mark.asyncio
    async def test_agent_start_starts_mcp_server(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENT_BACKEND", "cursor")
        cfg = _make_config(tmp_path, cursor_api_key="crsr_test_key")
        cfg.agent_backend = "cursor"

        from memclaw.agent import MemclawAgent

        agent = MemclawAgent(cfg, platform="telegram")
        assert isinstance(agent.backend, CursorAgentBackend)

        with patch.object(agent.index, "sync", new_callable=AsyncMock), patch.object(
            CursorAgentBackend, "on_agent_start", new_callable=AsyncMock
        ) as mock_start:
            await agent.start()
            mock_start.assert_awaited_once_with(agent._tools)

        with patch.object(
            CursorAgentBackend, "on_agent_shutdown", new_callable=AsyncMock
        ) as mock_stop:
            await agent.aclose()
            mock_stop.assert_awaited_once()


class TestAgentStartHooks:
    @staticmethod
    async def _start(backend):
        from loguru import logger

        lines: list[str] = []
        sink = logger.add(lambda m: lines.append(f"{m.record['level'].name} {m.record['message']}"))
        try:
            with patch.object(backend, "_ensure_mcp_server", new_callable=AsyncMock):
                await backend.on_agent_start(MagicMock())
        finally:
            logger.remove(sink)
        return lines

    @pytest.mark.asyncio
    async def test_installs_the_hooks_and_logs_their_status(self, tmp_path):
        backend = _backend(tmp_path)
        lines = await self._start(backend)
        assert cursor_hooks_installed(backend.config.memory_dir)
        assert lines == [
            "INFO Cursor tool-restriction hooks: ready (memclaw MCP provider='memclaw', "
            "setting_sources=project)",
        ]


class TestBridgeRobustness:
    @pytest.mark.asyncio
    async def test_dead_bridge_is_relaunched_before_the_next_call(self, tmp_path):
        backend = _backend(tmp_path)
        dead = _make_client(process=MagicMock(returncode=1))
        fresh = _make_client()
        with patch.object(
            backend._bridge, "launch", new_callable=AsyncMock, side_effect=[dead, fresh],
        ):
            assert await backend._bridge.get() is dead
            assert await backend._bridge.get() is fresh
        dead.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_running_bridge_is_reused(self, tmp_path):
        backend = _backend(tmp_path)
        alive = _make_client(process=MagicMock(returncode=None))
        with patch.object(backend._bridge, "launch", new_callable=AsyncMock, side_effect=[alive]):
            assert await backend._bridge.get() is alive
            assert await backend._bridge.get() is alive

    @pytest.mark.asyncio
    @pytest.mark.parametrize("next_step", ["get", "close"])
    async def test_a_caller_that_gives_up_does_not_orphan_the_launch(self, tmp_path, next_step):
        bridge = _backend(tmp_path)._bridge
        client, started = _make_client(), asyncio.Event()

        async def slow_launch():
            await started.wait()
            return client

        with patch.object(bridge, "launch", side_effect=slow_launch) as launch:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(bridge.get(), 0.01)
            started.set()
            if next_step == "get":
                assert await bridge.get() is client
            else:
                await bridge.close()
                client.aclose.assert_awaited_once()
        launch.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_bridge_that_died_before_anyone_used_it_is_relaunched(self, tmp_path):
        bridge = _backend(tmp_path)._bridge
        dead, fresh, started = _make_client(), _make_client(), asyncio.Event()
        dead._owned_bridge = MagicMock(process=MagicMock(returncode=1, stderr=None))

        async def launch():
            if started.is_set():
                return fresh
            await started.wait()
            return dead

        with patch.object(bridge, "launch", side_effect=launch):
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(bridge.get(), 0.01)
            started.set()
            await asyncio.sleep(0.01)
            assert await bridge.get() is fresh

    @pytest.mark.asyncio
    async def test_giving_up_on_a_one_shot_does_not_wait_for_its_agent_to_close(self, tmp_path):
        backend, client = _backend(tmp_path), _make_client()
        closed = []

        async def prompt(*args, **kwargs):
            try:
                await asyncio.sleep(60)
            finally:
                await asyncio.sleep(0.1)  # CloseAgent on a slow bridge
                closed.append(client.aclose.await_count)

        with (
            patch.object(backend._bridge, "launch", new_callable=AsyncMock, side_effect=[client]),
            patch("cursor_sdk.AsyncAgent.prompt", side_effect=prompt),
        ):
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(backend.run_one_shot(
                    task="consolidation", system_prompt="s", user_message="u"), 0.05)
            assert not closed
            await backend.on_agent_shutdown()
        assert closed == [0]  # before the bridge it runs on

    @pytest.mark.asyncio
    async def test_a_failed_launch_is_tried_again(self, tmp_path):
        bridge = _backend(tmp_path)._bridge
        client = _make_client()
        with patch.object(bridge, "launch", new_callable=AsyncMock,
                          side_effect=[RuntimeError("no node"), client]):
            with pytest.raises(RuntimeError, match="no node"):
                await bridge.get()
            assert await bridge.get() is client

    @pytest.mark.asyncio
    async def test_a_launch_that_fails_after_its_caller_gave_up_is_tried_again(self, tmp_path):
        bridge = _backend(tmp_path)._bridge
        client, fail = MagicMock(_owned_bridge=None), asyncio.Event()

        async def launch():
            if fail.is_set():
                return client
            await fail.wait()
            raise RuntimeError("no start")

        with patch.object(bridge, "launch", side_effect=launch) as launches:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(bridge.get(), 0.01)
            fail.set()
            await asyncio.sleep(0.01)
            assert await bridge.get() is client
        assert launches.call_count == 2

    def test_timeout_is_not_a_dead_bridge(self):
        from memclaw.backends.cursor.bridge import bridge_failed

        def raised_from(cause):
            exc = RuntimeError("run failed")
            exc.__cause__ = cause
            return exc

        assert bridge_failed(raised_from(httpx.ConnectError("refused")))
        assert not bridge_failed(raised_from(httpx.ReadTimeout("slow")))
        assert not bridge_failed(RuntimeError("agent error"))

    @pytest.mark.asyncio
    async def test_drain_survives_a_line_over_64_kib(self):
        from memclaw.backends.cursor.bridge import drain_stderr

        stream = asyncio.StreamReader()
        stream.feed_data(b"x" * 200_000 + b"\nok\n")
        stream.feed_eof()
        await drain_stderr(stream)  # reads to EOF without raising
        assert stream.at_eof()

    @pytest.mark.asyncio
    async def test_shutdown_tolerates_a_session_added_meanwhile(self, tmp_path):
        backend = _backend(tmp_path)
        backend._mcp_server = MagicMock(stop=AsyncMock())

        async def close_and_add(session):
            backend._sessions.setdefault("late", ChatAgent())

        backend._sessions["a"] = ChatAgent()
        with patch.object(ChatAgent, "close", autospec=True, side_effect=close_and_add):
            await backend.on_agent_shutdown()
        assert backend._sessions == {}


class TestCursorModelSelection:
    @pytest.fixture(autouse=True)
    def _env_file(self, tmp_path, monkeypatch):
        self.env_file = tmp_path / ".env"
        monkeypatch.setattr("memclaw.config.ENV_FILE", self.env_file)

    def _env(self) -> str:
        return self.env_file.read_text() if self.env_file.exists() else ""

    def test_supports_model_selection(self, tmp_path):
        backend = _backend(tmp_path)
        assert backend.supports_model_selection is True
        assert backend.model == "composer-2.5"
        assert backend.effort is None

    @pytest.mark.asyncio
    async def test_list_models_maps_sdk_models(self, tmp_path):
        backend = _backend(tmp_path)
        client = _make_client()
        client.models.list.return_value = [
            _sdk_model("composer-2.5"),
            _sdk_model("gpt-6", effort_values=("low", "medium", "high")),
        ]

        with _patched(backend, client):
            models = await backend.list_models()

        client.models.list.assert_awaited_once_with(api_key="crsr_test_key")
        assert [(m.id, m.display_name, m.effort_levels) for m in models] == [
            ("composer-2.5", "Composer-2.5", []),
            ("gpt-6", "Gpt-6", ["low", "medium", "high"]),
        ]

    @pytest.mark.asyncio
    async def test_set_model_persists_and_applies_on_next_send(self, tmp_path):
        backend = _backend(tmp_path)
        agent = _make_agent(replies=["One", "Two"])
        client = _make_client(create=[agent])
        client.models.list.return_value = [_sdk_model("composer-2.5"), _sdk_model("gpt-6")]

        with _patched(backend, client):
            await _turn(backend)
            assert await backend.set_model("gpt-6") == ""
            await _turn(backend)

        assert backend.model == "gpt-6"
        assert "CURSOR_MODEL=gpt-6" in self._env()
        assert agent.sent[0][1].model.id == "composer-2.5"
        assert agent.sent[1][1].model.id == "gpt-6"
        client.agents.create.assert_awaited_once()  # same agent, no reconnect

    @pytest.mark.asyncio
    async def test_set_unknown_model_raises(self, tmp_path):
        backend = _backend(tmp_path)
        client = _make_client()
        client.models.list.return_value = [_sdk_model("composer-2.5")]

        with _patched(backend, client), pytest.raises(ValueError, match="Unknown model"):
            await backend.set_model("nope")

    @pytest.mark.asyncio
    async def test_switch_is_refused_when_the_list_is_unavailable(self, tmp_path):
        backend = _backend(tmp_path)
        client = _make_client()
        client.models.list.side_effect = RuntimeError("offline")

        with _patched(backend, client), pytest.raises(ValueError, match="Couldn't load"):
            await backend.set_model("composr-2.5")
        assert backend.model == "composer-2.5"
        assert "CURSOR_MODEL" not in self._env()

    @pytest.mark.asyncio
    async def test_effort_is_sent_as_model_parameter(self, tmp_path):
        backend = _backend(tmp_path)
        agent = _make_agent()
        client = _make_client(create=[agent])
        client.models.list.return_value = [
            _sdk_model("gpt-6", effort_values=("low", "high")),
        ]

        with _patched(backend, client):
            await backend.set_model("gpt-6")
            assert await backend.effort_levels() == ["low", "high"]
            await backend.set_effort("HIGH")
            await _turn(backend)

        assert backend.effort == "high"
        assert "CURSOR_EFFORT=high" in self._env()
        selection = agent.sent[0][1].model
        assert selection.id == "gpt-6"
        assert [(p.id, p.value) for p in selection.params] == [("reasoning", "high")]

    @pytest.mark.asyncio
    async def test_effort_rejected_when_model_has_none(self, tmp_path):
        backend = _backend(tmp_path)
        client = _make_client()
        client.models.list.return_value = [_sdk_model("composer-2.5")]

        with _patched(backend, client):
            assert await backend.effort_levels() == []
            with pytest.raises(ValueError, match="doesn't support an effort"):
                await backend.set_effort("high")

    @pytest.mark.asyncio
    async def test_switching_to_model_without_effort_clears_it(self, tmp_path):
        backend = _backend(tmp_path, cursor_effort="high")
        client = _make_client()
        client.models.list.return_value = [
            _sdk_model("gpt-6", effort_values=("low", "high")),
            _sdk_model("composer-2.5"),
        ]

        with _patched(backend, client):
            note = await backend.set_model("composer-2.5")

        assert "doesn't support 'high'" in note
        assert backend.effort is None
        assert "CURSOR_EFFORT" not in self._env()

    @pytest.mark.asyncio
    async def test_model_and_effort_menus_list_cursor_models(self, tmp_path):
        from memclaw.bot.commands import select_model
        from memclaw.bot.telegram import effort_menu, model_menu

        backend = _backend(tmp_path)
        client = _make_client()
        client.models.list.return_value = [_sdk_model("composer-2.5"), _sdk_model("gpt-6")]

        with _patched(backend, client):
            _text, keyboard = await model_menu(backend)
            switched = await select_model(backend, "gpt-6")
            effort, effort_keyboard = await effort_menu(backend)

        buttons = [(b.text, b.callback_data) for row in keyboard.inline_keyboard for b in row]
        assert buttons == [("✓ Composer-2.5", "m:composer-2.5"), ("Gpt-6", "m:gpt-6")]
        assert switched.startswith("Switched to gpt-6.")
        assert "doesn't support an effort setting" in effort
        assert effort_keyboard is None


async def _empty_events():
    if False:  # pragma: no cover - async generator helper
        yield


async def _empty_messages():
    if False:  # pragma: no cover - async generator helper
        yield
