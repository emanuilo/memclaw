"""The real local models: search across languages, and voice input.

Downloads 1.3 GB on the first run. Set MEMCLAW_E2E_MODELS to a memory dir
whose .models/ to use (and fill) instead of a temporary one."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from memclaw.config import MemclawConfig
from memclaw.local_models import LocalModels
from memclaw.memory import MemoryVault
from memclaw.openai_client import silent_wav


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory) -> Path:
    base = os.environ.get("MEMCLAW_E2E_MODELS")
    return (Path(base) if base else tmp_path_factory.mktemp("local")) / ".models"


NOTES = {
    "insurance": "Car insurance policy with Generali, claim number 48213, expires in May.",
    "rent": "Dogovorio sam se sa stanodavcem da kirija ostane 600 evra do septembra.",
    "ramen": "Alex recommended a small ramen place near the station, Menya something.",
    "dentist": "Zubar me je naručio za 14. mart u 9 ujutru, treba da ponesem snimak.",
    "idea": "Idea on my run: build a habit tracker that only asks one question per day.",
    "allergy": "Mama je alergična na penicilin.",
    "flight": "Flight to Lisbon on Tuesday 7:40, TAP, seat 14C.",
    "marko": "Marko radi u Nordeusu kao dizajner i ima ćerku Lenu.",
    "wifi": "The wifi password at the cabin is on the fridge.",
    "shopping": "Kupiti hranu za mačku i filter za vodu.",
}
# Most ask in the other language than the note's, so keywords can't help.
QUESTIONS = {
    "when do I see the dentist": "dentist",
    "who suggested the noodle restaurant": "ramen",
    "what did I agree with my landlord about rent": "rent",
    "what drugs should my mother avoid": "allergy",
    "kad letim za Portugal": "flight",
    "polisa osiguranja za auto": "insurance",
    "aplikacija za navike": "idea",
    "name of Marko's daughter": "marko",
}


@pytest.mark.asyncio
async def test_search_finds_meaning_across_languages(tmp_path: Path, models_dir: Path):
    """The note is among the first 3 (the agent is given 5) for all but one
    question at most: the model's scores are close together, and it is known
    to rank "aplikacija za navike" (a habits app) lower."""
    config = MemclawConfig(memory_dir=tmp_path / "vault", search_voice_backend="local")
    models_dir.mkdir(parents=True, exist_ok=True)
    config.models_dir.symlink_to(models_dir, target_is_directory=True)
    for name, text in NOTES.items():
        (config.memory_dir / f"{name}.md").write_text(text)
    with MemoryVault(config) as vault:
        await vault.reindex()
        missed = [
            question for question, expected in QUESTIONS.items()
            if expected not in [Path(r.file_path).stem for r in await vault.search(question, limit=3)]
        ]
    assert len(missed) <= 1, missed


@pytest.mark.asyncio
async def test_the_end_of_a_long_text_counts(models_dir: Path):
    """2,000 words, far over what the model reads at once: two texts that
    differ only in their last sentence don't get the same vector."""
    filler = "We talked about the weather and the garden. " * 250
    first, second = await LocalModels(models_dir).embed(
        [f"passage: {filler}{end}" for end in ("Mum is allergic to penicillin.", "The car is red.")])
    assert first != second


@pytest.mark.asyncio
async def test_transcription_runs(models_dir: Path):
    text = await LocalModels(models_dir).transcribe(
        silent_wav(), filename="probe.wav", mime_type="audio/wav")
    assert isinstance(text, str)
