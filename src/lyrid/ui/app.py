"""Lyrid PySide6 application bootstrap, dual logging, exception hooks, and system tray."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from lyrid import __version__
from lyrid.core import get_logs_dir

from .theme import DARK_STYLESHEET, create_app_icon
from .toolbar import LyridToolbarWindow

logger = logging.getLogger(__name__)


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def configure_logging() -> Path:
    """Attach both console and rotating file log handlers under logs/lyrid_ui.log."""
    logs_dir = get_logs_dir()
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "lyrid_ui.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    # Avoid duplicate handlers if called twice in tests
    root_logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    return log_path


def install_exception_hooks() -> None:
    """Ensure uncaught main-thread and worker-thread exceptions are logged."""

    def _handle_excepthook(exc_type, exc_value, exc_tb) -> None:  # type: ignore[no-untyped-def]
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logger.critical("未捕获异常", exc_info=(exc_type, exc_value, exc_tb))

    def _handle_thread_excepthook(args: threading.ExceptHookArgs) -> None:
        logger.critical(
            "后台线程未捕获异常 (%s)",
            args.thread.name if args.thread else "unknown",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _handle_excepthook
    threading.excepthook = _handle_thread_excepthook


def build_ui_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lyrid-ui",
        description="启动 Lyrid 桌面悬浮工具条（支持传入待排队转写的音视频文件路径）",
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="可选：启动时自动加入队列的音视频文件路径",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="可选：覆盖默认 models/ 目录路径",
    )
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="启动时直接展开队列抽屉",
    )
    return parser


def _setup_system_tray(
    app: QApplication,
    window: LyridToolbarWindow,
) -> QSystemTrayIcon | None:
    if not QSystemTrayIcon.isSystemTrayAvailable():
        return None

    tray = QSystemTrayIcon(create_app_icon(64), app)
    tray.setToolTip(f"Lyrid {__version__}")

    menu = QMenu()

    toggle_action = QAction("显示 / 隐藏 Lyrid", menu)

    def _toggle_window() -> None:
        if window.isVisible():
            window.hide()
        else:
            window.show()
            window.raise_()
            window.activateWindow()

    toggle_action.triggered.connect(_toggle_window)
    menu.addAction(toggle_action)

    pin_action = QAction("窗口置顶", menu)
    pin_action.setCheckable(True)
    pin_action.setChecked(window._pin_btn.isChecked())
    pin_action.triggered.connect(window.set_always_on_top)
    window.pin_state_changed.connect(pin_action.setChecked)
    menu.addAction(pin_action)

    menu.addSeparator()

    quit_action = QAction("退出 Lyrid", menu)
    quit_action.triggered.connect(window.close)
    menu.addAction(quit_action)

    tray.setContextMenu(menu)

    def _on_tray_activated(reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            _toggle_window()

    tray.activated.connect(_on_tray_activated)
    tray.show()
    return tray


def main(argv: list[str] | None = None) -> int:
    _configure_stdio_utf8()
    parser = build_ui_parser()
    args = parser.parse_args(argv)

    log_path = configure_logging()
    install_exception_hooks()
    logger.info("启动 Lyrid UI %s (日志文件: %s)", __version__, log_path)

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Lyrid")
    app.setApplicationVersion(__version__)
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(create_app_icon(64))
    app.setStyleSheet(DARK_STYLESHEET)

    window = LyridToolbarWindow(models_dir=args.models_dir)
    if args.expanded:
        window.set_expanded(True, persist=False)

    tray = _setup_system_tray(app, window)

    # Ensure closing the main window quits the app even with system tray active
    orig_close_event = window.closeEvent

    def _close_and_quit(event) -> None:  # type: ignore[no-untyped-def]
        orig_close_event(event)
        if tray is not None:
            tray.hide()
        app.quit()

    window.closeEvent = _close_and_quit  # type: ignore[method-assign]

    window.show()

    if args.files:
        initial_paths = [Path(p) for p in args.files]
        added = window.enqueue_files(initial_paths)
        if added > 0:
            window.set_expanded(True, persist=False)

    exit_code = app.exec()
    logger.info("Lyrid UI 已退出 (code=%d)", exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
