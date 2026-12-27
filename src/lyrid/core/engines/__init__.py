"""L1 pluggable ASR engine protocols (offline, streaming, cloud, native OS)."""

from __future__ import annotations

from typing import Protocol


class ASREngine(Protocol):
    """Minimal protocol for pluggable ASR backends."""

    @property
    def engine_id(self) -> str: ...

    @property
    def supports_streaming(self) -> bool: ...


__all__ = ["ASREngine"]
