"""L0 local-first asset catalog loader (models, VAD, runtimes)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

CATALOG_PATH: Path = Path(__file__).resolve().parent / "catalog.json"


@dataclass(frozen=True)
class AssetSpec:
    """Declarative metadata for a downloadable local model or runtime asset."""

    id: str
    kind: str
    display_name: str
    rel_path: str
    required_paths: tuple[str, ...]
    sources: tuple[str, ...]
    backend: str | None = None
    license: str = ""


def load_catalog(path: Path | None = None) -> tuple[AssetSpec, ...]:
    """Load declared asset entries from catalog.json."""
    target = path or CATALOG_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    entries: list[AssetSpec] = []
    for item in payload.get("assets", ()):
        entries.append(
            AssetSpec(
                id=str(item["id"]),
                kind=str(item["kind"]),
                display_name=str(item["display_name"]),
                rel_path=str(item["rel_path"]),
                required_paths=tuple(str(p) for p in item.get("required_paths", ())),
                sources=tuple(str(u) for u in item.get("sources", ())),
                backend=item.get("backend"),
                license=str(item.get("license", "")),
            )
        )
    return tuple(entries)


__all__ = ["CATALOG_PATH", "AssetSpec", "load_catalog"]
