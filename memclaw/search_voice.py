"""What runs memory search (embeddings) and voice transcription: OpenAI, or
models on this computer. The setup wizard's question, saved as
SEARCH_VOICE_BACKEND; the rest of Memclaw calls `build_search_voice`.
"""

from __future__ import annotations

from typing import Protocol

from .config import MemclawConfig
from .local_models import LocalModels
from .openai_client import OpenAIClient


class SearchVoice(Protocol):
    """What memory search and voice messages need."""

    # Names the model in the index: vectors of different models can't be compared.
    @property
    def embedding_model(self) -> str: ...

    # Put in front of a search query / a stored text before it is embedded.
    @property
    def query_prefix(self) -> str: ...

    @property
    def passage_prefix(self) -> str: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...

    async def transcribe(self, audio: bytes, *, filename: str, mime_type: str) -> str: ...


def link_summarizer(models: SearchVoice) -> OpenAIClient | None:
    """What writes link summaries: OpenAI, when *models* uses it anyway."""
    return models if isinstance(models, OpenAIClient) else None


def build_search_voice(config: MemclawConfig) -> SearchVoice:
    """The one *config* chooses. Cheap: models load on first use."""
    if config.uses_local_models:
        return LocalModels(config.models_dir)
    return OpenAIClient(config.openai.api_key, embedding_model=config.memory.embedding_model)
