"""Reusable PySide6 widgets for Lyrid Toolbar and environment inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lyrid.core import (
    MODEL_NAMES,
    MODEL_SPECS,
    ModelManager,
    load_catalog,
)
from lyrid.core.audio import ensure_ffmpeg
from lyrid.platforms import get_platform_adapter, probe_cuda_status

SUPPORTED_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mkv",
        ".mov",
        ".avi",
        ".webm",
        ".flv",
        ".ts",
        ".m4v",
        ".wmv",
        ".mp3",
        ".m4a",
        ".wav",
        ".flac",
        ".ogg",
        ".opus",
        ".aac",
        ".wma",
        ".amr",
    }
)

MODEL_SHORT_LABELS: dict[str, str] = {
    "qwen3": "Qwen3",
    "funasr": "FunASR",
    "whisper-turbo": "Turbo",
    "whisper-v3": "V3",
}


def media_file_dialog_filter() -> str:
    exts = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_MEDIA_EXTENSIONS))
    return f"音视频文件 ({exts});;所有文件 (*.*)"


def extract_media_paths(raw_paths: Iterable[Path]) -> list[Path]:
    """Filter dropped/selected paths to supported media files (expanding dropped dirs 1 level)."""
    accepted: list[Path] = []
    seen: set[str] = set()

    def _add_if_media(candidate: Path) -> None:
        if not candidate.is_file():
            return
        if candidate.suffix.lower() not in SUPPORTED_MEDIA_EXTENSIONS:
            return
        resolved = candidate.resolve()
        key = str(resolved).lower()
        if key not in seen:
            seen.add(key)
            accepted.append(resolved)

    for raw in raw_paths:
        p = Path(raw).expanduser()
        if p.is_file():
            _add_if_media(p)
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file():
                    _add_if_media(child)
    return accepted


class ModelPillGroup(QWidget):
    """Row of pill toggle buttons for multi-model selection (guarantees >=1 selected)."""

    selection_changed = Signal(list)

    def __init__(
        self,
        models_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._models_dir = models_dir
        self._buttons: dict[str, QPushButton] = {}

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        for key in MODEL_NAMES:
            btn = QPushButton(MODEL_SHORT_LABELS.get(key, key), self)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setProperty("class", "modelPill")
            btn.clicked.connect(lambda checked, k=key: self._on_button_clicked(k, checked))
            layout.addWidget(btn)
            self._buttons[key] = btn

        self.refresh_readiness()

    def refresh_readiness(self) -> None:
        mgr = ModelManager(models_dir=self._models_dir)
        for key, btn in self._buttons.items():
            spec = MODEL_SPECS[key]
            missing = mgr.check_model_files(key)
            is_missing = bool(missing)
            btn.setProperty("missing", "true" if is_missing else "false")
            state_text = "就绪" if not is_missing else f"缺失 {len(missing)} 项文件"
            btn.setToolTip(f"{spec.display_name}\n{spec.description}\n状态: {state_text}")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def selected_models(self) -> list[str]:
        return [key for key in MODEL_NAMES if self._buttons[key].isChecked()]

    def set_selected_models(self, models: Iterable[str]) -> None:
        chosen = {m for m in models if m in self._buttons}
        if not chosen:
            chosen = {MODEL_NAMES[0]}
        for key, btn in self._buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key in chosen)
            btn.blockSignals(False)

    def _on_button_clicked(self, key: str, checked: bool) -> None:
        if not checked and not self.selected_models():
            # Keep at least one model checked
            btn = self._buttons[key]
            btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(False)
            return
        self.selection_changed.emit(self.selected_models())


class EnvironmentTab(QWidget):
    """Read-only environment & local model readiness panel driven by catalog.json."""

    refreshed = Signal()

    def __init__(
        self,
        models_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._models_dir = models_dir

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(8)

        # Summary header + action buttons
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        self._summary_label = QLabel(self)
        self._summary_label.setWordWrap(True)
        self._summary_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self._summary_label.setStyleSheet("color: #B4C0D6; font-size: 11.5px;")
        top_row.addWidget(self._summary_label, 1)

        open_models_btn = QPushButton("打开 models 目录", self)
        open_models_btn.setProperty("class", "subtleBtn")
        open_models_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        open_models_btn.clicked.connect(self._open_models_dir)
        top_row.addWidget(open_models_btn)

        refresh_btn = QPushButton("刷新检查", self)
        refresh_btn.setProperty("class", "subtleBtn")
        refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        refresh_btn.clicked.connect(self.refresh)
        top_row.addWidget(refresh_btn)

        layout.addLayout(top_row)

        # Catalog table
        self._table = QTableWidget(0, 4, self)
        self._table.setHorizontalHeaderLabels(["资产 ID", "名称", "状态", "本地相对路径"])
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(28)

        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)

        layout.addWidget(self._table, 1)

        hint_label = QLabel(
            "提示：本地模型清单来自 catalog.json；如需为 Whisper 启用本机 CUDA 加速，可运行 uv sync --extra cuda。",
            self,
        )
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet("color: #79849C; font-size: 11px;")
        layout.addWidget(hint_label)

        self.refresh()

    def _open_models_dir(self) -> None:
        mgr = ModelManager(models_dir=self._models_dir)
        mgr.models_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(mgr.models_dir)))

    def refresh(self) -> None:
        mgr = ModelManager(models_dir=self._models_dir)
        caps = get_platform_adapter().capabilities()
        cuda = probe_cuda_status()
        try:
            ffmpeg_info = ensure_ffmpeg()
        except RuntimeError:
            ffmpeg_info = "未检测到 ffmpeg（请检查 PATH 或 runtime/ffmpeg）"

        self._summary_label.setText(
            f"平台: {caps.os_name} ({caps.display_server})  |  "
            f"GPU: {cuda.reason}\n"
            f"模型目录: {mgr.models_dir}  |  FFmpeg: {ffmpeg_info}"
        )

        assets = load_catalog()
        self._table.setRowCount(len(assets))
        for row, spec in enumerate(assets):
            missing = [
                rel for rel in spec.required_paths if not (mgr.models_dir / rel).exists()
            ]
            status_text = "就绪" if not missing else f"缺失 {len(missing)} 项"
            kind_text = f"{spec.kind} / {spec.backend}" if spec.backend else spec.kind

            items = [
                QTableWidgetItem(spec.id),
                QTableWidgetItem(spec.display_name),
                QTableWidgetItem(status_text),
                QTableWidgetItem(spec.rel_path),
            ]
            items[0].setToolTip(f"类型: {kind_text} | License: {spec.license}")
            if missing:
                items[2].setForeground(QColor("#E7BC6C"))
                items[2].setToolTip("缺少:\n" + "\n".join(missing))
            else:
                items[2].setForeground(QColor("#65D4A6"))
            items[3].setToolTip(str(mgr.models_dir / spec.rel_path))

            for col, item in enumerate(items):
                self._table.setItem(row, col, item)

        self.refreshed.emit()
