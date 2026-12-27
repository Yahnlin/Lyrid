"""Background QThread transcription worker bridging lyrid.core callbacks to Qt signals."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, QThread, Signal

from lyrid.core import (
    ModelManager,
    TranscribeOptions,
    TranscriptionCallbacks,
    TranscriptionResult,
    TranscriptSegment,
    transcribe_file,
)

logger = logging.getLogger(__name__)


@dataclass
class QueueTask:
    """Represents one media file scheduled in the UI transcription queue."""

    task_id: str
    media_path: Path
    models: tuple[str, ...]
    status: str = "pending"  # pending | running | done | cancelled | failed
    progress: float = 0.0
    output_paths: list[Path] = field(default_factory=list)
    summary: str = ""
    error: str = ""


@dataclass(frozen=True)
class _RunJobCommand:
    task_id: str
    media_path: Path
    options: TranscribeOptions


class _UnloadCommand:
    pass


class _StopThreadCommand:
    pass


TranscribeFn = Callable[
    ...,
    list[TranscriptionResult],
]


class TranscriptionWorker(QObject):
    """Single-worker queue runner with shared ModelManager and automatic batch unload.

    The main UI thread owns the ordered QueueTask list (allowing lock-free add,
    reorder, remove, and retry). The UI submits one task at a time to this
    worker; while consecutive tasks run, the shared ModelManager stays warm.
    Once the queue drains or the user clicks Stop, the UI triggers
    `request_unload()` so all loaded models are immediately released.
    """

    task_started = Signal(str)
    status_message = Signal(str, str)  # (task_id, message)
    segment_ready = Signal(str, str)  # (task_id, formatted_line)
    task_progress = Signal(str, float)  # (task_id, 0.0..1.0)
    model_done = Signal(str, object)  # (task_id, TranscriptionResult)
    task_finished = Signal(str, list, str, bool)  # (task_id, results, error, cancelled)
    models_unloaded = Signal()
    loop_exited = Signal()

    def __init__(
        self,
        models_dir: Path | None = None,
        transcribe_fn: TranscribeFn = transcribe_file,
    ) -> None:
        super().__init__()
        self._manager = ModelManager(models_dir=models_dir)
        self._transcribe_fn = transcribe_fn
        self._commands: queue.Queue[object] = queue.Queue()
        self._cancel_event = threading.Event()
        self._active_lock = threading.Lock()
        self._is_running_job = False

    def submit_task(
        self,
        task_id: str,
        media_path: Path,
        options: TranscribeOptions,
    ) -> None:
        """Enqueue a single job for background execution."""
        self._cancel_event.clear()
        self._commands.put(
            _RunJobCommand(task_id=task_id, media_path=media_path, options=options)
        )

    def cancel_current(self) -> None:
        """Signal cancellation to the currently executing FFmpeg/VAD/ASR job."""
        self._cancel_event.set()

    def request_unload(self) -> None:
        """Ask the worker thread to release all cached models from RAM/VRAM."""
        self._commands.put(_UnloadCommand())

    def shutdown(self) -> None:
        """Cancel any active work and tell the worker loop to exit."""
        self._cancel_event.set()
        self._commands.put(_StopThreadCommand())

    def run(self) -> None:
        """Main worker loop executed inside its dedicated QThread."""
        logger.info("Lyrid 后台转写线程已启动")
        try:
            while True:
                cmd = self._commands.get()
                if isinstance(cmd, _StopThreadCommand):
                    self._unload_models()
                    break
                if isinstance(cmd, _UnloadCommand):
                    self._unload_models()
                    continue
                if isinstance(cmd, _RunJobCommand):
                    self._execute_job(cmd)
        finally:
            self._unload_models()
            logger.info("Lyrid 后台转写线程已退出")
            self.loop_exited.emit()

    def _unload_models(self) -> None:
        loaded = self._manager.loaded_models()
        if loaded:
            logger.info("自动卸载模型释放内存: %s", ", ".join(loaded))
            self._manager.unload_all()
            self.models_unloaded.emit()

    def _execute_job(self, cmd: _RunJobCommand) -> None:
        with self._active_lock:
            self._is_running_job = True

        self.task_started.emit(cmd.task_id)
        total_models = max(1, len(cmd.options.models))
        completed_models = 0

        def _on_status(msg: str) -> None:
            logger.info("[%s] %s", cmd.media_path.name, msg)
            self.status_message.emit(cmd.task_id, msg)

        def _on_segment(_seg: TranscriptSegment, line: str) -> None:
            self.segment_ready.emit(cmd.task_id, line)

        def _on_progress(current: float, total: float) -> None:
            if total <= 0:
                return
            model_ratio = max(0.0, min(1.0, current / total))
            overall = (completed_models + model_ratio) / float(total_models)
            self.task_progress.emit(cmd.task_id, max(0.0, min(1.0, overall)))

        def _on_done(res: TranscriptionResult) -> None:
            nonlocal completed_models
            completed_models += 1
            self.model_done.emit(cmd.task_id, res)

        callbacks = TranscriptionCallbacks(
            on_status=_on_status,
            on_segment=_on_segment,
            on_progress=_on_progress,
            on_done=_on_done,
        )

        results: list[TranscriptionResult] = []
        error_msg = ""
        cancelled = False

        try:
            results = self._transcribe_fn(
                media_path=cmd.media_path,
                options=cmd.options,
                manager=self._manager,
                callbacks=callbacks,
                cancel_event=self._cancel_event,
            )
            cancelled = self._cancel_event.is_set() or any(r.cancelled for r in results)
        except Exception as exc:
            logger.exception("转写任务失败: %s", cmd.media_path)
            error_msg = str(exc)
        finally:
            with self._active_lock:
                self._is_running_job = False

        self.task_finished.emit(cmd.task_id, results, error_msg, cancelled)


class WorkerController(QObject):
    """Owns the QThread + TranscriptionWorker lifecycle cleanly."""

    def __init__(
        self,
        models_dir: Path | None = None,
        transcribe_fn: TranscribeFn = transcribe_file,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._thread = QThread(self)
        self.worker = TranscriptionWorker(
            models_dir=models_dir,
            transcribe_fn=transcribe_fn,
        )
        self.worker.moveToThread(self._thread)
        self.worker.loop_exited.connect(self._thread.quit)
        self._thread.started.connect(self.worker.run)
        self._thread.start()

    def stop(self, timeout_ms: int = 5000) -> None:
        """Gracefully cancel work, unload models, and join the background thread."""
        self.worker.shutdown()
        self._thread.quit()
        if not self._thread.wait(timeout_ms):
            logger.warning("后台转写线程超时未退出，尝试强制终止")
            self._thread.terminate()
            self._thread.wait(1000)
