"""Whether memory search and voice transcription work: the check the wizard
runs after saving, and `memclaw doctor`. With OpenAI it tries the key on each
model; with local models it downloads them if needed and runs them."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable

from loguru import logger
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from ..config import MemclawConfig
from ..local_models import DOWNLOAD_SIZE, EMBEDDING, WHISPER, LocalModels, ModelDownloadError, is_supported
from ..openai_client import ProbeOutcome, probe_openai, silent_wav

_ENABLE_MODELS_HINT = (
    "[yellow]Enable the missing models for your project at[/yellow]\n"
    "[bold]https://platform.openai.com/settings/organization/limits[/bold]"
)


def ensure_local_models(config: MemclawConfig, console: Console) -> bool:
    """Download the local models unless they are there. Returns False, having
    told the user, if that failed; what was downloaded is kept."""
    if not is_supported():
        console.print(
            "[red]Error:[/red] local models don't run on this system's Python version. "
            "Install Memclaw with Python 3.13, or use OpenAI (SEARCH_VOICE_BACKEND=openai).")
        return False
    models = LocalModels(config.models_dir)
    if models.is_downloaded():
        return True
    console.print(
        f"\n[cyan]Downloading the search and voice models (about {DOWNLOAD_SIZE}, once)...[/cyan]")
    try:
        models.download()
    except ModelDownloadError as exc:
        console.print(f"[red]Error:[/red] the download failed: {escape(str(exc))}")
        console.print("Check your connection and run [bold]memclaw[/bold] again to continue.")
        return False
    return True


def check_after_setup(config: MemclawConfig, console: Console) -> None:
    """Try the models right after setup, so the user finds out about a
    problem now, not when their first voice message silently disappears."""
    if config.uses_local_models:
        if ensure_local_models(config, console):
            run_doctor(config, console)
        return
    if not config.openai.api_key:
        return
    console.print("\n[cyan]Checking OpenAI model access...[/cyan]")
    try:
        outcomes = asyncio.run(probe_openai(config.openai.api_key))
        print_outcomes(outcomes, console, title="OpenAI model access", hint=_ENABLE_MODELS_HINT)
    except Exception as exc:
        console.print(f"[yellow]Skipping model check:[/yellow] {exc}")


def run_doctor(config: MemclawConfig, console: Console) -> bool:
    """`memclaw doctor`: try every model Memclaw uses and print the report.
    Returns True if all of them work."""
    if config.uses_local_models:
        with console.status("[cyan]Trying the local models...[/cyan]"):
            outcomes = asyncio.run(_probe_local(LocalModels(config.models_dir)))
        print_outcomes(outcomes, console, title="Local models")
    else:
        with console.status("[cyan]Probing OpenAI...[/cyan]"):
            outcomes = asyncio.run(probe_openai(config.openai.api_key))
        print_outcomes(outcomes, console, title="OpenAI model access", hint=_ENABLE_MODELS_HINT)
    return all(outcome.ok for outcome in outcomes)


async def _probe_local(models: LocalModels) -> list[ProbeOutcome]:
    search = await _outcome("Embeddings (search)", EMBEDDING.name, models.embed(["ok"]))
    await models.close()  # not both in memory: a bot may be running with its own
    voice = await _outcome("Audio (voice messages)", WHISPER.name, models.transcribe(
        silent_wav(), filename="probe.wav", mime_type="audio/wav"))
    return [search, voice]


async def _outcome(name: str, model: str, call: Awaitable[object]) -> ProbeOutcome:
    try:
        await call
        return ProbeOutcome(name, model, True)
    except Exception as exc:
        logger.exception("{name} failed: {exc}", name=name, exc=exc)
        return ProbeOutcome(name, model, False, str(exc))


def print_outcomes(
    outcomes: list[ProbeOutcome], console: Console, *, title: str, hint: str = "",
) -> None:
    """Show what works as a panel, with *hint* under it if something doesn't."""
    all_ok = all(outcome.ok for outcome in outcomes)
    body = Text()
    for outcome in outcomes:
        body.append("✓" if outcome.ok else "✗", style="green" if outcome.ok else "red")
        body.append(f" {outcome.name}  ")
        body.append(f"({outcome.model})", style="dim")
        if not outcome.ok and outcome.error:
            body.append(f"\n  {outcome.error}", style="red")
        body.append("\n")
    if hint and not all_ok:
        body.append("\n")
        body.append_text(Text.from_markup(hint))
    console.print(Panel(body, title=title, border_style="green" if all_ok else "yellow"))
