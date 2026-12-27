"""L3 subtitle and transcript exporters (TXT, with SRT/VTT/ASS planned for v0.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

from lyrid.core.transcriber import TranscriptSegment


class SubtitleExporter(Protocol):
    """Minimal protocol for writing recognized/translated segments to disk."""

    @property
    def extension(self) -> str: ...

    def export(
        self,
        segments: Sequence[TranscriptSegment],
        output_path: Path,
    ) -> Path: ...


__all__ = ["SubtitleExporter"]
