"""Headless PySide6 smoke tests for Lyrid UI settings, queue operations, and worker lifecycle."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from lyrid.core import (
    TranscribeOptions,
    TranscriptionCallbacks,
    TranscriptionResult,
    TranscriptSegment,
)
from lyrid.ui.settings import UISettings, load_settings, save_settings
from lyrid.ui.theme import DARK_STYLESHEET, create_app_icon
from lyrid.ui.toolbar import COLLAPSED_HEIGHT, EXPANDED_HEIGHT, LyridToolbarWindow
from lyrid.ui.widgets import extract_media_paths


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    app.setStyleSheet(DARK_STYLESHEET)
    return app


def _process_events_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    QApplication.processEvents()
    return bool(predicate())


def test_settings_roundtrip_and_normalization(tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.json"
    saved = save_settings(
        UISettings(
            models=["qwen3", "invalid_model", "funasr", "qwen3"],
            device="invalid",
            threads=99,
            include_timestamps=False,
            auto_start=False,
            prompt="PySide6",
            always_on_top=False,
            expanded=True,
            window_x=120,
            window_y=80,
        ),
        path=cfg_path,
    )
    assert saved == cfg_path
    loaded = load_settings(cfg_path)
    assert loaded.models == ["qwen3", "funasr"]
    assert loaded.device == "auto"
    assert loaded.threads == 32
    assert loaded.include_timestamps is False
    assert loaded.auto_start is False
    assert loaded.prompt == "PySide6"
    assert loaded.always_on_top is False
    assert loaded.expanded is True
    assert (loaded.window_x, loaded.window_y) == (120, 80)


def test_extract_media_paths_filters_extensions_and_expands_folder(tmp_path: Path) -> None:
    media_a = tmp_path / "clip.mp4"
    media_b = tmp_path / "voice.m4a"
    ignored = tmp_path / "notes.txt"
    for f in (media_a, media_b, ignored):
        f.write_bytes(b"0")

    found = extract_media_paths([tmp_path, media_a])
    assert found == [media_a.resolve(), media_b.resolve()]


def test_toolbar_queue_reorder_remove_and_execution(qapp: QApplication, tmp_path: Path) -> None:
    icon = create_app_icon(32)
    assert not icon.isNull()

    f1 = tmp_path / "first.mp4"
    f2 = tmp_path / "second.mkv"
    f3 = tmp_path / "third.mp3"
    for f in (f1, f2, f3):
        f.write_bytes(b"fake")

    executed_order: list[str] = []
    unloaded_flag = {"count": 0}

    def fake_transcribe(
        media_path: Path,
        options: TranscribeOptions,
        manager=None,
        callbacks: TranscriptionCallbacks | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[TranscriptionResult]:
        executed_order.append(media_path.name)
        if manager is not None:
            # Simulate a cached model so we can verify unload_all() runs after batch
            manager._cache["qwen3"] = object()  # type: ignore[assignment]
        out_path = media_path.with_name(f"{media_path.stem}_qwen3.txt")
        out_path.write_text("[00:00:00] hello\n", encoding="utf-8")
        if callbacks and callbacks.on_status:
            callbacks.on_status(f"mock decoding {media_path.name}")
        if callbacks and callbacks.on_segment:
            seg = TranscriptSegment(start=0.0, end=1.0, text="hello")
            callbacks.on_segment(seg, "[00:00:00] hello")
        if callbacks and callbacks.on_progress:
            callbacks.on_progress(1.0, 1.0)
        res = TranscriptionResult(
            input_path=media_path,
            output_path=out_path,
            model_name="qwen3",
            audio_duration=1.0,
            elapsed_seconds=0.1,
            rtf=0.1,
            segment_count=1,
            device="cpu",
            cancelled=False,
        )
        if callbacks and callbacks.on_done:
            callbacks.on_done(res)
        return [res]

    settings_path = tmp_path / "ui_settings.json"
    save_settings(UISettings(auto_start=False, expanded=False), path=settings_path)

    win = LyridToolbarWindow(
        settings_path=settings_path,
        models_dir=tmp_path,
        transcribe_fn=fake_transcribe,
    )
    win._worker_ctrl.worker.models_unloaded.connect(
        lambda: unloaded_flag.__setitem__("count", unloaded_flag["count"] + 1)
    )

    try:
        assert win.height() == COLLAPSED_HEIGHT
        win.set_expanded(True)
        assert win.height() == EXPANDED_HEIGHT

        # Model pills guarantee at least one checked
        win._model_pills.set_selected_models(["qwen3"])
        win._model_pills._buttons["qwen3"].click()
        assert win._model_pills.selected_models() == ["qwen3"]

        # Enqueue 3 files without auto-start
        added = win.enqueue_files([f1, f2, f3])
        assert added == 3
        assert [t.media_path.name for t in win.tasks()] == ["first.mp4", "second.mkv", "third.mp3"]

        # Reorder: move third.mp3 up above second.mkv
        win._queue_table.selectRow(2)
        assert win.move_selected_task(-1) is True
        assert [t.media_path.name for t in win.tasks()] == ["first.mp4", "third.mp3", "second.mkv"]

        # Remove second.mkv (row 2)
        win._queue_table.selectRow(2)
        assert win.remove_selected_tasks() == 1
        assert [t.media_path.name for t in win.tasks()] == ["first.mp4", "third.mp3"]

        # Start queue and wait for both to finish + auto model unload
        win.start_queue()
        finished = _process_events_until(
            lambda: all(t.status == "done" for t in win.tasks()) and unloaded_flag["count"] >= 1,
            timeout=5.0,
        )
        assert finished, f"Queue did not finish cleanly: {win.tasks()}"
        assert executed_order == ["first.mp4", "third.mp3"]
        assert unloaded_flag["count"] >= 1
        assert win.clear_completed_tasks() == 2
        assert win.tasks() == []
    finally:
        win.close()
        QApplication.processEvents()
