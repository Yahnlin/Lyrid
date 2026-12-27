"""L3 pluggable translation provider protocols (OpenAI-compatible, Ollama, DeepL, etc.)."""

from __future__ import annotations

from typing import Protocol


class TranslatorProvider(Protocol):
    """Minimal protocol for realtime and offline subtitle translation backends."""

    @property
    def provider_id(self) -> str: ...

    def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str | None = None,
        context: tuple[str, ...] = (),
    ) -> str: ...


__all__ = ["TranslatorProvider"]
