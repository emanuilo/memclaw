"""memclaw.bot.links: URLs in a message, and what a failed summary gives."""
from __future__ import annotations

import pytest

from memclaw.bot.links import LinkProcessor


class _FailingOpenAI:
    async def chat(self, messages):
        raise RuntimeError("quota")


def test_extract_urls():
    links = LinkProcessor(_FailingOpenAI())
    text = "see https://a.com/x, and (https://b.org/y). again: https://a.com/x!"
    assert links.extract_urls(text) == ["https://a.com/x", "https://b.org/y"]


@pytest.mark.asyncio
async def test_failed_summary_is_no_summary():
    """None, as for a page that couldn't be fetched, so no link note is added."""
    openai = _FailingOpenAI()
    assert await LinkProcessor(openai).summarize("page", "https://a.com", openai) is None


@pytest.mark.asyncio
async def test_without_openai_the_pages_of_a_message_share_a_limit(monkeypatch):
    links = LinkProcessor(None)

    async def _fetch(url):
        return "x" * 5000

    monkeypatch.setattr(links, "fetch_content", _fetch)
    found = await links.process_links(" ".join(f"https://a.com/{n}" for n in range(20)))
    assert sum(len(link["content"]) for link in found) == 10_000


@pytest.mark.asyncio
async def test_without_openai_the_page_text_is_handed_over(monkeypatch):
    links = LinkProcessor(None)
    pages = {"https://a.com": "page text", "https://b.org": None}

    async def _fetch(url):
        return pages[url]

    monkeypatch.setattr(links, "fetch_content", _fetch)
    assert await links.process_links("https://a.com https://b.org") == [
        {"url": "https://a.com", "content": "page text"}, {"url": "https://b.org", "content": None},
    ]
