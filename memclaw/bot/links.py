"""Links: find the URLs in a message, fetch each page and summarize it (or,
without OpenAI, hand over its text for the agent to read)."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from curl_cffi.requests import AsyncSession
from loguru import logger

from ..openai_client import OpenAIClient


# Without summaries, the page texts of one message share this many characters:
# they stay in the conversation, like a PDF's text.
_MAX_CONTENT_CHARS = 10_000


class LinkProcessor:
    """Extract URLs from text, fetch page content, and generate summaries."""

    def __init__(self, openai: OpenAIClient | None):
        """*openai* writes the summaries; None leaves the page text as it is."""
        self.openai = openai
        self._url_re = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)

    def extract_urls(self, text: str) -> list[str]:
        urls = self._url_re.findall(text)
        seen: set[str] = set()
        cleaned: list[str] = []
        for url in urls:
            url = url.rstrip(".,;:!?")
            try:
                parsed = urlparse(url)
                if parsed.scheme and parsed.netloc and url not in seen:
                    seen.add(url)
                    cleaned.append(url)
            except ValueError:  # urlparse rejects e.g. a malformed IPv6 host
                continue
        return cleaned

    async def fetch_content(self, url: str, timeout: float = 10.0) -> str | None:
        try:
            async with AsyncSession() as session:
                response = await session.get(
                    url,
                    timeout=timeout,
                    allow_redirects=True,
                    impersonate="chrome120",
                )
                response.raise_for_status()

                if "text/html" not in response.headers.get("content-type", ""):
                    return None

                return self._extract_text(response.text)
        except Exception as exc:
            logger.warning("fetch_content failed for {url}: {exc}", url=url, exc=exc)
            return None

    @staticmethod
    def _extract_text(html: str, max_chars: int = 5000) -> str:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        main = (
            soup.find("article")
            or soup.find("main")
            or soup.find(class_=re.compile(r"content|article|post", re.I))
            or soup.find("body")
        )
        text = (
            main.get_text(separator=" ", strip=True)
            if main
            else soup.get_text(separator=" ", strip=True)
        )
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]

    async def summarize(self, content: str, url: str, openai: OpenAIClient) -> str | None:
        """The page's summary, or None if the summary call failed (logged),
        the same as for a page that couldn't be fetched: the agent gets no
        summary rather than the error text presented as one."""
        try:
            return await openai.chat([
                {
                    "role": "system",
                    "content": (
                        "Summarize this web content concisely. "
                        "Focus on main points. Keep it under 50 tokens."
                    ),
                },
                {"role": "user", "content": f"Summarize content from {url}:\n\n{content}"},
            ])
        except Exception as exc:
            logger.exception("summarize failed for {url}: {exc}", url=url, exc=exc)
            return None

    async def process_links(self, text: str) -> list[dict]:
        """Extract URLs, fetch content, summarize. Returns [{url, summary}];
        the summary is None when the page couldn't be fetched or summarized.
        Without OpenAI: [{url, content}], None when it couldn't be fetched."""
        urls = self.extract_urls(text)
        results: list[dict] = []

        for url in urls:
            content = await self.fetch_content(url)
            if self.openai is None:
                results.append({"url": url, "content": content})
                continue
            summary = await self.summarize(content, url, self.openai) if content else None
            results.append({"url": url, "summary": summary})

        if self.openai is None:
            fetched = [r for r in results if r["content"]]
            for result in fetched:
                result["content"] = result["content"][:_MAX_CONTENT_CHARS // len(fetched)]
        return results
