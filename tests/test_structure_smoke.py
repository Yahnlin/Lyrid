"""Smoke tests verifying the Lyrid package layout, paths, catalog, and platform adapters."""

from __future__ import annotations

from pathlib import Path

import lyrid
from lyrid.core import (
    MODEL_NAMES,
    ModelManager,
    TranscribeOptions,
    get_app_root,
    get_models_dir,
    load_catalog,
    parse_model_list,
)
from lyrid.platforms import get_platform_adapter, probe_cuda_status


def test_app_root_and_models_dir() -> None:
    root = get_app_root()
    assert (root / "pyproject.toml").is_file()
    assert get_models_dir() == root / "models"


def test_catalog_declares_all_builtin_models() -> None:
    assets = load_catalog()
    ids = {a.id for a in assets}
    assert "silero-vad" in ids
    for model_name in MODEL_NAMES:
        assert model_name in ids


def test_parse_model_list_deduplicates_and_validates() -> None:
    assert parse_model_list("qwen3, funasr, qwen3") == ("qwen3", "funasr")


def test_platform_adapter_and_device_probe() -> None:
    caps = get_platform_adapter().capabilities()
    assert caps.os_name in ("windows", "macos", "linux")
    status = probe_cuda_status()
    assert status.gpu_count >= 0
    assert isinstance(status.reason, str) and status.reason


def test_options_and_model_manager(tmp_path: Path) -> None:
    opts = TranscribeOptions(models=("qwen3",), models_dir=tmp_path)
    assert opts.device == "auto"
    mgr = ModelManager(models_dir=tmp_path)
    missing = mgr.check_model_files("qwen3")
    assert len(missing) > 0
    assert lyrid.__version__.startswith("0.2")
