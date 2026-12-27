"""Persistent UI settings with schema normalization and multi-monitor bounds safety."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lyrid.core import (
    DEFAULT_MODEL,
    DEFAULT_THREADS,
    MODEL_SPECS,
    get_settings_path,
)
from lyrid.platforms import DEFAULT_DEVICE, DEVICE_CHOICES

logger = logging.getLogger(__name__)


@dataclass
class UISettings:
    """User preferences persisted across Lyrid UI sessions."""

    models: list[str] = field(default_factory=lambda: [DEFAULT_MODEL])
    device: str = DEFAULT_DEVICE
    threads: int = DEFAULT_THREADS
    include_timestamps: bool = True
    auto_start: bool = True
    prompt: str = ""
    always_on_top: bool = True
    expanded: bool = False
    window_x: int | None = None
    window_y: int | None = None

    def normalized(self) -> UISettings:
        valid_models = [m for m in self.models if m in MODEL_SPECS]
        # Preserve order while deduplicating
        deduped: list[str] = []
        for m in valid_models:
            if m not in deduped:
                deduped.append(m)
        if not deduped:
            deduped = [DEFAULT_MODEL]

        device = self.device if self.device in DEVICE_CHOICES else DEFAULT_DEVICE
        threads = max(1, min(32, int(self.threads)))

        return UISettings(
            models=deduped,
            device=device,
            threads=threads,
            include_timestamps=bool(self.include_timestamps),
            auto_start=bool(self.auto_start),
            prompt=str(self.prompt or ""),
            always_on_top=bool(self.always_on_top),
            expanded=bool(self.expanded),
            window_x=int(self.window_x) if isinstance(self.window_x, (int, float)) else None,
            window_y=int(self.window_y) if isinstance(self.window_y, (int, float)) else None,
        )


def load_settings(path: Path | None = None) -> UISettings:
    """Load settings.json, falling back gracefully to defaults on missing or invalid file."""
    target = path or get_settings_path()
    if not target.is_file():
        return UISettings()

    try:
        raw: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return UISettings()
        defaults = asdict(UISettings())
        merged = {k: raw.get(k, v) for k, v in defaults.items()}
        return UISettings(**merged).normalized()
    except Exception as exc:
        logger.warning("读取配置失败，已回退默认配置 (%s): %s", target, exc)
        return UISettings()


def save_settings(settings: UISettings, path: Path | None = None) -> Path:
    """Persist settings atomically to settings.json."""
    target = path or get_settings_path()
    normalized = settings.normalized()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(asdict(normalized), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(target)
    return target
