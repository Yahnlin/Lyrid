"""Cross-platform path resolution supporting source tree, portable mode, and frozen builds."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from platformdirs import user_config_path, user_data_path, user_log_path

APP_NAME: str = "Lyrid"


def is_frozen() -> bool:
    """Return True when running from a frozen bundle (PyInstaller/Nuitka/cx_Freeze)."""
    return bool(getattr(sys, "frozen", False))


def get_app_root() -> Path:
    """Return the read-only application root (repo root in dev, exe folder when frozen)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    # src/lyrid/core/paths.py -> parents[3] is repository root
    return Path(__file__).resolve().parents[3]


def is_portable_mode(app_root: Path | None = None) -> bool:
    """Return True if Lyrid should store writable data next to the app root."""
    root = app_root or get_app_root()
    return (
        (root / ".portable").exists()
        or (root / "models").is_dir()
        or (root / "pyproject.toml").is_file()
    )


def get_data_dir() -> Path:
    """Return the base writable data directory (models/runtime/logs)."""
    env_override = os.environ.get("LYRID_DATA_DIR")
    if env_override:
        return Path(env_override).expanduser().resolve()

    root = get_app_root()
    if is_portable_mode(root):
        return root
    return Path(user_data_path(APP_NAME, appauthor=False))


def get_models_dir(override: Path | None = None) -> Path:
    """Return the models root directory."""
    if override is not None:
        return Path(override).expanduser().resolve()
    env_override = os.environ.get("LYRID_MODELS_DIR")
    if env_override:
        return Path(env_override).expanduser().resolve()
    return get_data_dir() / "models"


def get_runtime_dir() -> Path:
    """Return the directory for downloaded local runtimes (e.g., ffmpeg, CUDA libs)."""
    return get_data_dir() / "runtime"


def get_logs_dir() -> Path:
    """Return the directory for application logs."""
    root = get_app_root()
    if is_portable_mode(root):
        return root / "logs"
    return Path(user_log_path(APP_NAME, appauthor=False))


def get_settings_path() -> Path:
    """Return the path to user settings.json."""
    root = get_app_root()
    if is_portable_mode(root):
        return root / "settings.json"
    return Path(user_config_path(APP_NAME, appauthor=False)) / "settings.json"
