"""Frameless dark minimalist Lyrid Toolbar with expandable transcription queue drawer."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Iterable

from PySide6.QtCore import QPoint, Qt, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QGuiApplication,
    QMouseEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lyrid.core import (
    MODEL_NAMES,
    TranscribeOptions,
    TranscriptionResult,
    transcribe_file,
)
from lyrid.platforms import probe_cuda_status

from .settings import UISettings, load_settings, save_settings
from .widgets import (
    MODEL_SHORT_LABELS,
    EnvironmentTab,
    ModelPillGroup,
    extract_media_paths,
    media_file_dialog_filter,
)
from .worker import QueueTask, TranscribeFn, WorkerController

logger = logging.getLogger(__name__)

WINDOW_WIDTH = 830
COLLAPSED_HEIGHT = 60
EXPANDED_HEIGHT = 510

_STATUS_TEXT = {
    "pending": "排队中",
    "running": "转写中",
    "done": "已完成",
    "cancelled": "已取消",
    "failed": "失败",
}

_STATUS_COLOR = {
    "pending": "#9AA6BF",
    "running": "#75B1FF",
    "done": "#63D2A5",
    "cancelled": "#E7BC6C",
    "failed": "#F28B9C",
}


class LyridToolbarWindow(QWidget):
    """Compact floating toolbar with expandable multi-file queue drawer."""

    minimize_to_tray_requested = Signal()
    pin_state_changed = Signal(bool)

    def __init__(
        self,
        settings_path: Path | None = None,
        models_dir: Path | None = None,
        transcribe_fn: TranscribeFn = transcribe_file,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings_path = settings_path
        self._models_dir = models_dir
        self._settings: UISettings = load_settings(settings_path)

        self._tasks: list[QueueTask] = []
        self._active_task_id: str | None = None
        self._user_stopped: bool = False
        self._last_output_path: Path | None = None
        self._drag_offset: QPoint | None = None
        self._is_shutting_down: bool = False

        self._worker_ctrl = WorkerController(
            models_dir=models_dir,
            transcribe_fn=transcribe_fn,
            parent=self,
        )

        self._setup_window_flags()
        self._build_ui()
        self._connect_worker_signals()
        self._apply_settings_to_ui()
        self._restore_geometry()
        self._refresh_gpu_badge()
        self._update_controls_state()

    # ------------------------------------------------------------------
    # Window setup & layout
    # ------------------------------------------------------------------
    def _setup_window_flags(self) -> None:
        self.setWindowTitle("Lyrid")
        self.setAcceptDrops(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window
        if self._settings.always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)
        self.setFixedWidth(WINDOW_WIDTH)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(0)

        self._root_frame = QFrame(self)
        self._root_frame.setObjectName("rootFrame")
        self._root_frame.setProperty("dragActive", "false")
        outer.addWidget(self._root_frame)

        root_layout = QVBoxLayout(self._root_frame)
        root_layout.setContentsMargins(10, 6, 10, 6)
        root_layout.setSpacing(6)

        # ---- Top compact toolbar ----
        top_bar = QFrame(self._root_frame)
        top_bar.setObjectName("topBar")
        top_bar.setFixedHeight(40)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(7)

        brand_dot = QLabel("✦", top_bar)
        brand_dot.setObjectName("brandDot")
        top_layout.addWidget(brand_dot)

        brand_label = QLabel("Lyrid", top_bar)
        brand_label.setObjectName("brandLabel")
        top_layout.addWidget(brand_label)

        self._add_btn = QPushButton("+ 添加 / 拖入音视频", top_bar)
        self._add_btn.setObjectName("dropAddButton")
        self._add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_btn.setToolTip("点击选择文件，或直接将多个音视频文件/文件夹拖到窗口中排队")
        self._add_btn.clicked.connect(self._on_pick_files)
        top_layout.addWidget(self._add_btn)

        self._model_pills = ModelPillGroup(models_dir=self._models_dir, parent=top_bar)
        self._model_pills.selection_changed.connect(self._on_models_changed)
        top_layout.addWidget(self._model_pills)

        top_layout.addStretch(1)

        self._status_pill = QLabel("空闲", top_bar)
        self._status_pill.setObjectName("statusPill")
        self._status_pill.setProperty("state", "idle")
        top_layout.addWidget(self._status_pill)

        self._top_run_btn = QPushButton("▶", top_bar)
        self._top_run_btn.setProperty("class", "iconBtn")
        self._top_run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._top_run_btn.setToolTip("开始队列转写")
        self._top_run_btn.clicked.connect(self._on_top_run_or_stop)
        top_layout.addWidget(self._top_run_btn)

        self._open_last_btn = QPushButton("↗", top_bar)
        self._open_last_btn.setProperty("class", "iconBtn")
        self._open_last_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_last_btn.setToolTip("打开最近一次输出文本")
        self._open_last_btn.setEnabled(False)
        self._open_last_btn.clicked.connect(self._on_open_last_output)
        top_layout.addWidget(self._open_last_btn)

        self._pin_btn = QPushButton("📌", top_bar)
        self._pin_btn.setProperty("class", "iconBtn")
        self._pin_btn.setCheckable(True)
        self._pin_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pin_btn.setToolTip("切换窗口置顶")
        self._pin_btn.clicked.connect(self.set_always_on_top)
        top_layout.addWidget(self._pin_btn)

        self._expand_btn = QPushButton("▾", top_bar)
        self._expand_btn.setProperty("class", "iconBtn")
        self._expand_btn.setCheckable(True)
        self._expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._expand_btn.setToolTip("展开 / 收起队列与设置抽屉")
        self._expand_btn.clicked.connect(self.set_expanded)
        top_layout.addWidget(self._expand_btn)

        self._tray_btn = QPushButton("—", top_bar)
        self._tray_btn.setProperty("class", "iconBtn")
        self._tray_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._tray_btn.setToolTip("隐藏到系统托盘")
        self._tray_btn.clicked.connect(self._on_minimize_to_tray)
        top_layout.addWidget(self._tray_btn)

        self._close_btn = QPushButton("×", top_bar)
        self._close_btn.setObjectName("closeBtn")
        self._close_btn.setProperty("class", "iconBtn")
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.setToolTip("退出 Lyrid")
        self._close_btn.clicked.connect(self.close)
        top_layout.addWidget(self._close_btn)

        root_layout.addWidget(top_bar)

        # ---- Ultra-thin progress bar ----
        self._progress_bar = QProgressBar(self._root_frame)
        self._progress_bar.setObjectName("thinProgress")
        self._progress_bar.setRange(0, 1000)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.hide()
        root_layout.addWidget(self._progress_bar)

        # ---- Expandable drawer ----
        self._drawer_widget = QWidget(self._root_frame)
        drawer_layout = QVBoxLayout(self._drawer_widget)
        drawer_layout.setContentsMargins(0, 2, 0, 2)
        drawer_layout.setSpacing(8)

        divider = QFrame(self._drawer_widget)
        divider.setObjectName("drawerDivider")
        drawer_layout.addWidget(divider)

        # Segmented drawer tab bar
        tab_bar = QHBoxLayout()
        tab_bar.setSpacing(4)

        self._tab_queue_btn = QPushButton("离线队列", self._drawer_widget)
        self._tab_queue_btn.setProperty("class", "tabBtn")
        self._tab_queue_btn.setCheckable(True)
        self._tab_queue_btn.setChecked(True)
        self._tab_queue_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._tab_queue_btn.clicked.connect(lambda: self._switch_tab(0))
        tab_bar.addWidget(self._tab_queue_btn)

        self._tab_env_btn = QPushButton("模型与环境", self._drawer_widget)
        self._tab_env_btn.setProperty("class", "tabBtn")
        self._tab_env_btn.setCheckable(True)
        self._tab_env_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._tab_env_btn.clicked.connect(lambda: self._switch_tab(1))
        tab_bar.addWidget(self._tab_env_btn)

        tab_bar.addStretch(1)

        self._gpu_badge = QLabel("GPU 检查中...", self._drawer_widget)
        self._gpu_badge.setObjectName("gpuBadge")
        tab_bar.addWidget(self._gpu_badge)

        drawer_layout.addLayout(tab_bar)

        self._stack = QStackedWidget(self._drawer_widget)
        self._stack.addWidget(self._build_queue_tab())
        self._env_tab = EnvironmentTab(models_dir=self._models_dir, parent=self._drawer_widget)
        self._env_tab.refreshed.connect(self._on_env_refreshed)
        self._stack.addWidget(self._env_tab)
        drawer_layout.addWidget(self._stack, 1)

        root_layout.addWidget(self._drawer_widget, 1)

    def _build_queue_tab(self) -> QWidget:
        page = QWidget(self._drawer_widget)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(8)

        # Settings row
        cfg_row = QHBoxLayout()
        cfg_row.setSpacing(8)

        dev_label = QLabel("设备", page)
        dev_label.setObjectName("sectionTitle")
        cfg_row.addWidget(dev_label)

        self._device_combo = QComboBox(page)
        self._device_combo.addItem("自动 (auto)", "auto")
        self._device_combo.addItem("GPU (cuda)", "cuda")
        self._device_combo.addItem("CPU", "cpu")
        self._device_combo.setFixedWidth(104)
        self._device_combo.currentIndexChanged.connect(self._persist_settings)
        cfg_row.addWidget(self._device_combo)

        thr_label = QLabel("线程", page)
        thr_label.setObjectName("sectionTitle")
        cfg_row.addWidget(thr_label)

        self._threads_spin = QSpinBox(page)
        self._threads_spin.setRange(1, 32)
        self._threads_spin.setFixedWidth(58)
        self._threads_spin.valueChanged.connect(self._persist_settings)
        cfg_row.addWidget(self._threads_spin)

        self._ts_check = QCheckBox("时间戳", page)
        self._ts_check.setToolTip("输出 [HH:MM:SS] 时间戳前缀")
        self._ts_check.stateChanged.connect(self._persist_settings)
        cfg_row.addWidget(self._ts_check)

        self._auto_start_check = QCheckBox("入队自动开始", page)
        self._auto_start_check.setToolTip("空闲时拖入或添加文件后立即开始排队转写")
        self._auto_start_check.stateChanged.connect(self._persist_settings)
        cfg_row.addWidget(self._auto_start_check)

        self._prompt_input = QLineEdit(page)
        self._prompt_input.setPlaceholderText("Whisper 专有名词 Prompt (可选)")
        self._prompt_input.editingFinished.connect(self._persist_settings)
        cfg_row.addWidget(self._prompt_input, 1)

        layout.addLayout(cfg_row)

        # Queue action bar
        q_bar = QHBoxLayout()
        q_bar.setSpacing(5)

        self._queue_summary_label = QLabel("任务队列 (0)", page)
        self._queue_summary_label.setObjectName("sectionTitle")
        q_bar.addWidget(self._queue_summary_label)

        q_bar.addStretch(1)

        self._start_queue_btn = QPushButton("▶ 开始队列", page)
        self._start_queue_btn.setObjectName("primaryActionBtn")
        self._start_queue_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._start_queue_btn.clicked.connect(self.start_queue)
        q_bar.addWidget(self._start_queue_btn)

        self._stop_queue_btn = QPushButton("■ 停止", page)
        self._stop_queue_btn.setObjectName("stopActionBtn")
        self._stop_queue_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stop_queue_btn.clicked.connect(self.stop_queue)
        self._stop_queue_btn.hide()
        q_bar.addWidget(self._stop_queue_btn)

        self._move_up_btn = QPushButton("↑", page)
        self._move_up_btn.setProperty("class", "subtleBtn")
        self._move_up_btn.setToolTip("将选中待转任务上移")
        self._move_up_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._move_up_btn.clicked.connect(lambda: self.move_selected_task(-1))
        q_bar.addWidget(self._move_up_btn)

        self._move_down_btn = QPushButton("↓", page)
        self._move_down_btn.setProperty("class", "subtleBtn")
        self._move_down_btn.setToolTip("将选中待转任务下移")
        self._move_down_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._move_down_btn.clicked.connect(lambda: self.move_selected_task(1))
        q_bar.addWidget(self._move_down_btn)

        self._retry_btn = QPushButton("重试", page)
        self._retry_btn.setProperty("class", "subtleBtn")
        self._retry_btn.setToolTip("重新排队失败或已取消的任务")
        self._retry_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._retry_btn.clicked.connect(self.retry_failed_or_cancelled)
        q_bar.addWidget(self._retry_btn)

        self._remove_btn = QPushButton("移除", page)
        self._remove_btn.setProperty("class", "subtleBtn")
        self._remove_btn.setToolTip("移除选中的非运行中任务")
        self._remove_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._remove_btn.clicked.connect(self.remove_selected_tasks)
        q_bar.addWidget(self._remove_btn)

        self._clear_done_btn = QPushButton("清已完成", page)
        self._clear_done_btn.setProperty("class", "subtleBtn")
        self._clear_done_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_done_btn.clicked.connect(self.clear_completed_tasks)
        q_bar.addWidget(self._clear_done_btn)

        layout.addLayout(q_bar)

        # Queue table
        self._queue_table = QTableWidget(0, 4, page)
        self._queue_table.setHorizontalHeaderLabels(["文件", "模型", "状态", "耗时 / RTF"])
        self._queue_table.setAlternatingRowColors(True)
        self._queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._queue_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._queue_table.verticalHeader().setVisible(False)
        self._queue_table.verticalHeader().setDefaultSectionSize(28)
        self._queue_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._queue_table.customContextMenuRequested.connect(self._on_queue_context_menu)
        self._queue_table.cellDoubleClicked.connect(self._on_queue_double_clicked)
        self._queue_table.itemSelectionChanged.connect(self._update_controls_state)

        q_header = self._queue_table.horizontalHeader()
        q_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        q_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        q_header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        q_header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        layout.addWidget(self._queue_table, 3)

        # Live streaming output header + view
        log_bar = QHBoxLayout()
        log_bar.setSpacing(6)
        log_title = QLabel("实时转写预览", page)
        log_title.setObjectName("sectionTitle")
        log_bar.addWidget(log_title)
        log_bar.addStretch(1)

        copy_log_btn = QPushButton("复制", page)
        copy_log_btn.setProperty("class", "subtleBtn")
        copy_log_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        copy_log_btn.clicked.connect(self._copy_log_text)
        log_bar.addWidget(copy_log_btn)

        clear_log_btn = QPushButton("清空", page)
        clear_log_btn.setProperty("class", "subtleBtn")
        clear_log_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_log_btn.clicked.connect(self._clear_log_text)
        log_bar.addWidget(clear_log_btn)

        layout.addLayout(log_bar)

        self._log_view = QPlainTextEdit(page)
        self._log_view.setObjectName("logView")
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumBlockCount(2000)
        self._log_view.setPlaceholderText(
            "拖入音视频文件到工具条即可开始排队转写；识别出的文本与状态会在此实时流式输出。"
        )
        layout.addWidget(self._log_view, 2)

        return page

    # ------------------------------------------------------------------
    # Settings & geometry
    # ------------------------------------------------------------------
    def _apply_settings_to_ui(self) -> None:
        s = self._settings
        self._model_pills.set_selected_models(s.models)

        idx = self._device_combo.findData(s.device)
        if idx >= 0:
            self._device_combo.blockSignals(True)
            self._device_combo.setCurrentIndex(idx)
            self._device_combo.blockSignals(False)

        self._threads_spin.blockSignals(True)
        self._threads_spin.setValue(s.threads)
        self._threads_spin.blockSignals(False)

        self._ts_check.blockSignals(True)
        self._ts_check.setChecked(s.include_timestamps)
        self._ts_check.blockSignals(False)

        self._auto_start_check.blockSignals(True)
        self._auto_start_check.setChecked(s.auto_start)
        self._auto_start_check.blockSignals(False)

        self._prompt_input.setText(s.prompt)

        self._pin_btn.blockSignals(True)
        self._pin_btn.setChecked(s.always_on_top)
        self._pin_btn.blockSignals(False)

        self.set_expanded(s.expanded, persist=False)

    def _collect_settings(self) -> UISettings:
        pos = self.pos()
        return UISettings(
            models=self._model_pills.selected_models(),
            device=str(self._device_combo.currentData() or "auto"),
            threads=int(self._threads_spin.value()),
            include_timestamps=self._ts_check.isChecked(),
            auto_start=self._auto_start_check.isChecked(),
            prompt=self._prompt_input.text().strip(),
            always_on_top=self._pin_btn.isChecked(),
            expanded=self._expand_btn.isChecked(),
            window_x=pos.x(),
            window_y=pos.y(),
        ).normalized()

    def _persist_settings(self) -> None:
        self._settings = self._collect_settings()
        try:
            save_settings(self._settings, self._settings_path)
        except Exception as exc:
            logger.warning("保存配置失败: %s", exc)

    def _restore_geometry(self) -> None:
        target_height = EXPANDED_HEIGHT if self._settings.expanded else COLLAPSED_HEIGHT
        self.setFixedHeight(target_height)

        x, y = self._settings.window_x, self._settings.window_y
        if x is not None and y is not None and self._is_position_visible(x, y):
            self.move(x, y)
            return

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            cx = avail.left() + max(0, (avail.width() - self.width()) // 2)
            cy = avail.top() + 48
            self.move(cx, cy)

    def _is_position_visible(self, x: int, y: int) -> bool:
        anchor = QPoint(x + self.width() // 2, y + 24)
        for screen in QGuiApplication.screens():
            if screen.availableGeometry().contains(anchor):
                return True
        return False

    def _clamp_vertical_to_screen(self) -> None:
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        x, y = self.x(), self.y()
        if y + self.height() > avail.bottom():
            y = max(avail.top(), avail.bottom() - self.height())
        if x + self.width() > avail.right():
            x = max(avail.left(), avail.right() - self.width())
        self.move(x, y)

    # ------------------------------------------------------------------
    # Window controls & drag-and-drop
    # ------------------------------------------------------------------
    def set_expanded(self, expanded: bool, persist: bool = True) -> None:
        self._expand_btn.blockSignals(True)
        self._expand_btn.setChecked(expanded)
        self._expand_btn.setText("▴" if expanded else "▾")
        self._expand_btn.blockSignals(False)

        self._drawer_widget.setVisible(expanded)
        self.setFixedHeight(EXPANDED_HEIGHT if expanded else COLLAPSED_HEIGHT)
        if expanded:
            self._clamp_vertical_to_screen()
        if persist:
            self._persist_settings()

    def set_always_on_top(self, on_top: bool) -> None:
        self._pin_btn.blockSignals(True)
        self._pin_btn.setChecked(on_top)
        self._pin_btn.blockSignals(False)

        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on_top)
        if was_visible:
            self.show()
            self.raise_()
        self._persist_settings()
        self.pin_state_changed.emit(on_top)

    def _switch_tab(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        self._tab_queue_btn.setChecked(index == 0)
        self._tab_env_btn.setChecked(index == 1)
        if index == 1:
            self._env_tab.refresh()

    def _on_env_refreshed(self) -> None:
        self._model_pills.refresh_readiness()
        self._refresh_gpu_badge()

    def _refresh_gpu_badge(self) -> None:
        cuda = probe_cuda_status()
        if cuda.whisper_cuda_ready:
            self._gpu_badge.setText(f"CUDA 就绪 ({cuda.gpu_count})")
            self._gpu_badge.setProperty("ready", "true")
            self._gpu_badge.setToolTip(cuda.reason)
        elif cuda.gpu_count > 0:
            self._gpu_badge.setText("GPU 缺运行库 (CPU)")
            self._gpu_badge.setProperty("ready", "warn")
            self._gpu_badge.setToolTip(f"{cuda.reason}\n启用命令: {cuda.install_hint}")
        else:
            self._gpu_badge.setText("CPU 模式")
            self._gpu_badge.setProperty("ready", "false")
            self._gpu_badge.setToolTip(cuda.reason)
        self._gpu_badge.style().unpolish(self._gpu_badge)
        self._gpu_badge.style().polish(self._gpu_badge)

    def _on_minimize_to_tray(self) -> None:
        self._persist_settings()
        self.hide()
        self.minimize_to_tray_requested.emit()

    def _on_models_changed(self, _models: list[str]) -> None:
        self._persist_settings()

    def _set_drag_highlight(self, active: bool) -> None:
        self._root_frame.setProperty("dragActive", "true" if active else "false")
        self._root_frame.style().unpolish(self._root_frame)
        self._root_frame.style().polish(self._root_frame)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_drag_highlight(True)
            return
        event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_drag_highlight(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_drag_highlight(False)
        urls = event.mimeData().urls()
        raw_paths = [Path(u.toLocalFile()) for u in urls if u.isLocalFile()]
        added = self.enqueue_files(raw_paths)
        if added == 0 and raw_paths:
            self._append_log("[提示] 拖入的项目中未发现支持的音视频文件。")
            self._set_status_pill("格式不支持", "error")
        event.acceptProposedAction()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            child = self.childAt(event.position().toPoint())
            if not isinstance(
                child,
                (QPushButton, QComboBox, QSpinBox, QLineEdit, QCheckBox, QTableWidget, QPlainTextEdit),
            ):
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            self._persist_settings()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # ------------------------------------------------------------------
    # Queue operations (main-thread owned, race-free)
    # ------------------------------------------------------------------
    def tasks(self) -> list[QueueTask]:
        """Return a shallow copy of current queue tasks."""
        return list(self._tasks)

    def _on_pick_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择要加入队列的音视频文件",
            "",
            media_file_dialog_filter(),
        )
        if files:
            self.enqueue_files([Path(f) for f in files])

    def enqueue_files(
        self,
        raw_paths: Iterable[Path],
        auto_start_override: bool | None = None,
    ) -> int:
        """Filter and append media files to the transcription queue."""
        media_paths = extract_media_paths(raw_paths)
        if not media_paths:
            return 0

        models = tuple(self._model_pills.selected_models() or [MODEL_NAMES[0]])
        for path in media_paths:
            task = QueueTask(
                task_id=uuid.uuid4().hex[:10],
                media_path=path,
                models=models,
            )
            self._tasks.append(task)
            self._append_task_row(task)

        self._append_log(
            f"[队列] 已添加 {len(media_paths)} 个文件 ({self._format_models(models)})"
        )
        if len(self._tasks) > 1 and not self._expand_btn.isChecked():
            # Keep compact if user prefers, just show clear queue badge on top bar
            pass

        should_start = (
            self._auto_start_check.isChecked()
            if auto_start_override is None
            else auto_start_override
        )
        if should_start and self._active_task_id is None:
            self.start_queue()
        else:
            self._update_controls_state()

        return len(media_paths)

    def start_queue(self) -> None:
        """Start processing pending queue tasks sequentially."""
        if self._active_task_id is not None:
            return
        self._user_stopped = False
        self._dispatch_next_pending()

    def stop_queue(self) -> None:
        """Stop the current task and pause remaining queued items."""
        self._user_stopped = True
        if self._active_task_id is not None:
            self._worker_ctrl.worker.cancel_current()
            self._append_log("[提示] 正在停止当前任务并释放模型内存...")
            self._set_status_pill("正在停止...", "running")
        self._update_controls_state()

    def _on_top_run_or_stop(self) -> None:
        if self._active_task_id is not None:
            self.stop_queue()
        else:
            self.start_queue()

    def _dispatch_next_pending(self) -> None:
        next_task = next((t for t in self._tasks if t.status == "pending"), None)
        if next_task is None:
            self._active_task_id = None
            self._progress_bar.hide()
            self._progress_bar.setValue(0)
            self._worker_ctrl.worker.request_unload()
            self._update_controls_state()
            return

        self._active_task_id = next_task.task_id
        next_task.status = "running"
        next_task.progress = 0.0
        next_task.error = ""
        next_task.summary = "准备中..."
        self._refresh_task_row(next_task.task_id)

        options = TranscribeOptions(
            models=next_task.models,
            threads=int(self._threads_spin.value()),
            device=str(self._device_combo.currentData() or "auto"),
            include_timestamps=self._ts_check.isChecked(),
            prompt=self._prompt_input.text().strip() or None,
            models_dir=self._models_dir,
        )
        self._progress_bar.setValue(0)
        self._progress_bar.show()
        self._update_controls_state()
        self._worker_ctrl.worker.submit_task(next_task.task_id, next_task.media_path, options)

    def move_selected_task(self, delta: int) -> bool:
        """Move a single selected pending task up (-1) or down (+1) in the queue."""
        rows = self._selected_rows()
        if len(rows) != 1:
            return False
        idx = rows[0]
        target = idx + delta
        if target < 0 or target >= len(self._tasks):
            return False
        if self._tasks[idx].status != "pending" or self._tasks[target].status != "pending":
            return False

        self._tasks[idx], self._tasks[target] = self._tasks[target], self._tasks[idx]
        self._rebuild_queue_table(select_row=target)
        self._update_controls_state()
        return True

    def remove_selected_tasks(self) -> int:
        """Remove selected non-running tasks from the queue."""
        rows = sorted(self._selected_rows(), reverse=True)
        removed = 0
        for row in rows:
            if 0 <= row < len(self._tasks) and self._tasks[row].status != "running":
                del self._tasks[row]
                removed += 1
        if removed:
            self._rebuild_queue_table()
            self._update_controls_state()
        return removed

    def clear_completed_tasks(self) -> int:
        """Remove all finished (done/cancelled/failed) items from the queue."""
        before = len(self._tasks)
        self._tasks = [t for t in self._tasks if t.status in ("pending", "running")]
        removed = before - len(self._tasks)
        if removed:
            self._rebuild_queue_table()
            self._update_controls_state()
        return removed

    def retry_failed_or_cancelled(self) -> int:
        """Reset selected (or all) failed/cancelled tasks back to pending."""
        rows = self._selected_rows()
        candidates = (
            [self._tasks[r] for r in rows if 0 <= r < len(self._tasks)]
            if rows
            else self._tasks
        )
        retried = 0
        for task in candidates:
            if task.status in ("failed", "cancelled"):
                task.status = "pending"
                task.progress = 0.0
                task.error = ""
                task.summary = ""
                task.output_paths.clear()
                self._refresh_task_row(task.task_id)
                retried += 1

        if retried:
            self._append_log(f"[队列] 已重新排队 {retried} 个任务")
            if self._auto_start_check.isChecked() and self._active_task_id is None:
                self.start_queue()
            else:
                self._update_controls_state()
        return retried

    # ------------------------------------------------------------------
    # Worker signal handlers
    # ------------------------------------------------------------------
    def _connect_worker_signals(self) -> None:
        w = self._worker_ctrl.worker
        w.task_started.connect(self._on_task_started)
        w.status_message.connect(self._on_worker_status)
        w.segment_ready.connect(self._on_worker_segment)
        w.task_progress.connect(self._on_worker_progress)
        w.model_done.connect(self._on_worker_model_done)
        w.task_finished.connect(self._on_worker_task_finished)
        w.models_unloaded.connect(self._on_models_unloaded)

    def _find_task(self, task_id: str) -> tuple[int, QueueTask] | tuple[None, None]:
        for idx, task in enumerate(self._tasks):
            if task.task_id == task_id:
                return idx, task
        return None, None

    def _on_task_started(self, task_id: str) -> None:
        _, task = self._find_task(task_id)
        if task is None:
            return
        self._append_log(
            f"─── 开始任务: {task.media_path.name} ({self._format_models(task.models)}) ───"
        )
        self._update_controls_state()

    def _on_worker_status(self, _task_id: str, msg: str) -> None:
        self._append_log(f"[INFO] {msg}")

    def _on_worker_segment(self, _task_id: str, line: str) -> None:
        self._append_log(line)

    def _on_worker_progress(self, task_id: str, ratio: float) -> None:
        _, task = self._find_task(task_id)
        if task is None:
            return
        task.progress = ratio
        self._progress_bar.setValue(int(ratio * 1000))
        self._refresh_task_row(task_id)
        self._update_status_pill()

    def _on_worker_model_done(self, task_id: str, result_obj: object) -> None:
        if not isinstance(result_obj, TranscriptionResult):
            return
        _, task = self._find_task(task_id)
        if task is not None and result_obj.output_path not in task.output_paths:
            task.output_paths.append(result_obj.output_path)
        self._last_output_path = result_obj.output_path
        self._open_last_btn.setEnabled(True)
        tag = "已取消" if result_obj.cancelled else "完成"
        self._append_log(
            f"[{tag}] {result_obj.model_name} ({result_obj.device}) | "
            f"片段 {result_obj.segment_count} | 耗时 {result_obj.elapsed_seconds:.2f}s | "
            f"RTF {result_obj.rtf:.3f} -> {result_obj.output_path.name}"
        )

    def _on_worker_task_finished(
        self,
        task_id: str,
        results: list[TranscriptionResult],
        error_msg: str,
        cancelled: bool,
    ) -> None:
        _, task = self._find_task(task_id)
        if task is not None:
            if error_msg:
                task.status = "failed"
                task.error = error_msg
                task.summary = error_msg.splitlines()[0][:60]
                self._append_log(f"[错误] {task.media_path.name}: {error_msg}")
            elif cancelled:
                task.status = "cancelled"
                task.summary = "已取消"
            else:
                task.status = "done"
                task.progress = 1.0
                if results:
                    total_elapsed = sum(r.elapsed_seconds for r in results)
                    avg_rtf = sum(r.rtf for r in results) / len(results)
                    task.summary = f"{total_elapsed:.1f}s · RTF {avg_rtf:.2f}"
                    task.output_paths = [r.output_path for r in results]
                    self._last_output_path = results[-1].output_path
                    self._open_last_btn.setEnabled(True)
                else:
                    task.summary = "完成"
            self._refresh_task_row(task_id)

        self._active_task_id = None

        if self._is_shutting_down:
            return

        if self._user_stopped:
            self._progress_bar.hide()
            self._progress_bar.setValue(0)
            self._worker_ctrl.worker.request_unload()
            self._update_controls_state()
            return

        # Continue next queued item while keeping loaded models warm
        self._dispatch_next_pending()

    def _on_models_unloaded(self) -> None:
        self._append_log("[内存] 本批队列结束，已自动卸载模型释放内存。")

    # ------------------------------------------------------------------
    # Table rendering & context actions
    # ------------------------------------------------------------------
    def _format_models(self, models: Iterable[str]) -> str:
        return " + ".join(MODEL_SHORT_LABELS.get(m, m) for m in models)

    def _append_task_row(self, task: QueueTask) -> None:
        row = self._queue_table.rowCount()
        self._queue_table.insertRow(row)
        self._populate_row(row, task)

    def _refresh_task_row(self, task_id: str) -> None:
        idx, task = self._find_task(task_id)
        if idx is not None and task is not None and idx < self._queue_table.rowCount():
            self._populate_row(idx, task)

    def _rebuild_queue_table(self, select_row: int | None = None) -> None:
        self._queue_table.setRowCount(len(self._tasks))
        for row, task in enumerate(self._tasks):
            self._populate_row(row, task)
        if select_row is not None and 0 <= select_row < len(self._tasks):
            self._queue_table.selectRow(select_row)

    def _populate_row(self, row: int, task: QueueTask) -> None:
        name_item = QTableWidgetItem(task.media_path.name)
        name_item.setToolTip(str(task.media_path))

        model_item = QTableWidgetItem(self._format_models(task.models))

        status_label = _STATUS_TEXT.get(task.status, task.status)
        if task.status == "running" and task.progress > 0:
            status_label = f"转写中 {int(task.progress * 100)}%"
        status_item = QTableWidgetItem(status_label)
        status_item.setForeground(QColor(_STATUS_COLOR.get(task.status, "#C8D0E0")))

        summary_item = QTableWidgetItem(task.summary or ("等待中" if task.status == "pending" else ""))
        if task.error:
            summary_item.setToolTip(task.error)
        elif task.output_paths:
            summary_item.setToolTip("\n".join(str(p) for p in task.output_paths))

        for col, item in enumerate((name_item, model_item, status_item, summary_item)):
            self._queue_table.setItem(row, col, item)

    def _selected_rows(self) -> list[int]:
        model = self._queue_table.selectionModel()
        if model is None:
            return []
        return sorted({idx.row() for idx in model.selectedRows()})

    def _on_queue_double_clicked(self, row: int, _col: int) -> None:
        if not (0 <= row < len(self._tasks)):
            return
        task = self._tasks[row]
        if task.output_paths and task.output_paths[0].is_file():
            self._open_path(task.output_paths[0])
        elif task.media_path.parent.is_dir():
            self._open_path(task.media_path.parent)

    def _on_queue_context_menu(self, pos: QPoint) -> None:
        row = self._queue_table.rowAt(pos.y())
        if not (0 <= row < len(self._tasks)):
            return
        task = self._tasks[row]
        menu = QMenu(self)

        if task.output_paths:
            for out in task.output_paths:
                act = menu.addAction(f"打开 {out.name}")
                act.triggered.connect(lambda _=False, p=out: self._open_path(p))

        act_dir = menu.addAction("打开所在文件夹")
        act_dir.triggered.connect(lambda: self._open_path(task.media_path.parent))

        menu.addSeparator()
        if task.status == "pending":
            act_up = menu.addAction("上移")
            act_up.triggered.connect(lambda: self.move_selected_task(-1))
            act_down = menu.addAction("下移")
            act_down.triggered.connect(lambda: self.move_selected_task(1))
        elif task.status in ("failed", "cancelled"):
            act_retry = menu.addAction("重新排队")
            act_retry.triggered.connect(self.retry_failed_or_cancelled)

        if task.status != "running":
            act_remove = menu.addAction("从队列移除")
            act_remove.triggered.connect(self.remove_selected_tasks)

        menu.exec(self._queue_table.viewport().mapToGlobal(pos))

    def _on_open_last_output(self) -> None:
        if self._last_output_path is None:
            return
        if self._last_output_path.is_file():
            self._open_path(self._last_output_path)
        elif self._last_output_path.parent.is_dir():
            self._open_path(self._last_output_path.parent)

    def _open_path(self, path: Path) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # ------------------------------------------------------------------
    # Status, buttons & log helpers
    # ------------------------------------------------------------------
    def _update_controls_state(self) -> None:
        running = self._active_task_id is not None
        pending_count = sum(1 for t in self._tasks if t.status == "pending")
        done_count = sum(1 for t in self._tasks if t.status == "done")
        retryable_count = sum(1 for t in self._tasks if t.status in ("failed", "cancelled"))
        finished_count = sum(
            1 for t in self._tasks if t.status in ("done", "failed", "cancelled")
        )

        self._queue_summary_label.setText(
            f"任务队列 ({len(self._tasks)} · 待转 {pending_count} · 完成 {done_count})"
        )

        self._start_queue_btn.setVisible(not running)
        self._start_queue_btn.setEnabled(pending_count > 0)
        self._stop_queue_btn.setVisible(running)

        self._top_run_btn.setText("■" if running else "▶")
        self._top_run_btn.setToolTip("停止当前转写与队列" if running else "开始排队转写")
        self._top_run_btn.setEnabled(running or pending_count > 0)

        sel = self._selected_rows()
        can_move = (
            len(sel) == 1
            and 0 <= sel[0] < len(self._tasks)
            and self._tasks[sel[0]].status == "pending"
        )
        self._move_up_btn.setEnabled(
            can_move and sel[0] > 0 and self._tasks[sel[0] - 1].status == "pending"
        )
        self._move_down_btn.setEnabled(
            can_move
            and sel[0] + 1 < len(self._tasks)
            and self._tasks[sel[0] + 1].status == "pending"
        )
        self._remove_btn.setEnabled(
            any(0 <= r < len(self._tasks) and self._tasks[r].status != "running" for r in sel)
        )
        self._retry_btn.setEnabled(retryable_count > 0)
        self._clear_done_btn.setEnabled(finished_count > 0)

        self._update_status_pill()

    def _update_status_pill(self) -> None:
        pending_count = sum(1 for t in self._tasks if t.status == "pending")
        done_count = sum(1 for t in self._tasks if t.status == "done")
        failed_count = sum(1 for t in self._tasks if t.status == "failed")

        if self._active_task_id is not None:
            _, active = self._find_task(self._active_task_id)
            pct = int((active.progress if active else 0.0) * 100)
            tail = f" · 余{pending_count}" if pending_count else ""
            self._set_status_pill(f"转写 {pct}%{tail}", "running")
        elif pending_count > 0:
            self._set_status_pill(f"待转 {pending_count}", "idle")
        elif failed_count > 0 and done_count == 0:
            self._set_status_pill(f"失败 {failed_count}", "error")
        elif done_count > 0:
            self._set_status_pill(f"完成 {done_count}", "done")
        else:
            self._set_status_pill("空闲", "idle")

    def _set_status_pill(self, text: str, state: str) -> None:
        self._status_pill.setText(text)
        if self._status_pill.property("state") != state:
            self._status_pill.setProperty("state", state)
            self._status_pill.style().unpolish(self._status_pill)
            self._status_pill.style().polish(self._status_pill)

    def _append_log(self, text: str) -> None:
        self._log_view.appendPlainText(text)
        sb = self._log_view.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def _copy_log_text(self) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._log_view.toPlainText())

    def _clear_log_text(self) -> None:
        self._log_view.clear()

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._is_shutting_down = True
        self._persist_settings()
        self._worker_ctrl.stop()
        super().closeEvent(event)
