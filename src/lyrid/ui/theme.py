"""Dark minimalist visual theme and programmatic app icon for Lyrid."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)

DARK_STYLESHEET: str = """
* {
    font-family: "Segoe UI", "Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 12px;
    color: #E6EAF2;
}

QFrame#rootFrame {
    background-color: #141720;
    border: 1px solid #262C3D;
    border-radius: 14px;
}

QFrame#rootFrame[dragActive="true"] {
    border: 1.5px solid #5B9BFF;
    background-color: #171D2B;
}

QFrame#topBar {
    background-color: transparent;
    border: none;
}

QFrame#drawerDivider {
    background-color: #222838;
    max-height: 1px;
    min-height: 1px;
}

QLabel#brandLabel {
    color: #F4F7FF;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.4px;
    padding: 0 4px 0 2px;
}

QLabel#brandDot {
    color: #6BA6FF;
    font-size: 14px;
    font-weight: 700;
}

QLabel#statusPill {
    background-color: #1D2230;
    border: 1px solid #2A3144;
    border-radius: 9px;
    color: #9AA6BF;
    font-size: 11px;
    padding: 0 10px;
    min-height: 24px;
    max-height: 24px;
}

QLabel#statusPill[state="running"] {
    background-color: #18263F;
    border-color: #365C99;
    color: #82B5FF;
}

QLabel#statusPill[state="done"] {
    background-color: #162B24;
    border-color: #295E4B;
    color: #63D2A5;
}

QLabel#statusPill[state="error"] {
    background-color: #311B22;
    border-color: #6E2F40;
    color: #F28B9C;
}

QLabel#gpuBadge {
    background-color: #1B202E;
    border: 1px solid #2A3144;
    border-radius: 8px;
    color: #9AA6BF;
    font-size: 11px;
    padding: 2px 8px;
}

QLabel#gpuBadge[ready="true"] {
    background-color: #152B23;
    border-color: #265D49;
    color: #65D4A6;
}

QLabel#gpuBadge[ready="warn"] {
    background-color: #2C2418;
    border-color: #66502A;
    color: #E7BC6C;
}

QLabel#sectionTitle {
    color: #8F9BB3;
    font-size: 11px;
    font-weight: 600;
}

QPushButton#dropAddButton {
    background-color: #1C2130;
    border: 1px dashed #36415C;
    border-radius: 9px;
    color: #CFD8EB;
    padding: 5px 11px;
    font-weight: 500;
}

QPushButton#dropAddButton:hover {
    background-color: #22293B;
    border-color: #5B9BFF;
    color: #FFFFFF;
}

QPushButton#dropAddButton:pressed {
    background-color: #192030;
}

QPushButton[class="modelPill"] {
    background-color: #1B202D;
    border: 1px solid #2B3245;
    border-radius: 9px;
    color: #8E99B0;
    padding: 3px 10px;
    min-height: 20px;
    font-size: 11.5px;
    font-weight: 500;
}

QPushButton[class="modelPill"]:hover {
    border-color: #465374;
    color: #DCE3F2;
}

QPushButton[class="modelPill"]:checked {
    background-color: #213456;
    border: 1px solid #5B9BFF;
    color: #EAF2FF;
    font-weight: 600;
}

QPushButton[class="modelPill"][missing="true"] {
    border-style: dotted;
    color: #6C7488;
}

QPushButton[class="iconBtn"] {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    color: #9AA6BF;
    padding: 2px;
    min-width: 26px;
    max-width: 26px;
    min-height: 26px;
    max-height: 26px;
    font-size: 13px;
}

QPushButton[class="iconBtn"]:hover {
    background-color: #22283A;
    border-color: #2F3850;
    color: #F2F5FC;
}

QPushButton[class="iconBtn"]:checked {
    background-color: #203152;
    border-color: #4A7DD6;
    color: #8FC0FF;
}

QPushButton[class="iconBtn"]:disabled {
    color: #475066;
}

QPushButton#closeBtn:hover {
    background-color: #4A212B;
    border-color: #7D3344;
    color: #FFD7DE;
}

QPushButton#primaryActionBtn {
    background-color: #274880;
    border: 1px solid #4A80DF;
    border-radius: 8px;
    color: #F0F6FF;
    padding: 4px 10px;
    font-weight: 600;
    font-size: 11.5px;
}

QPushButton#primaryActionBtn:hover {
    background-color: #30589C;
}

QPushButton#primaryActionBtn:disabled {
    background-color: #1B202C;
    border-color: #272E40;
    color: #535D73;
}

QPushButton#stopActionBtn {
    background-color: #49232C;
    border: 1px solid #8A3D4F;
    border-radius: 8px;
    color: #FFD9E0;
    padding: 4px 10px;
    font-weight: 600;
    font-size: 11.5px;
}

QPushButton#stopActionBtn:hover {
    background-color: #5F2C38;
}

QPushButton[class="subtleBtn"] {
    background-color: #1B202E;
    border: 1px solid #2B3246;
    border-radius: 7px;
    color: #BCC6DB;
    padding: 3px 9px;
    font-size: 11.5px;
}

QPushButton[class="subtleBtn"]:hover {
    background-color: #242B3E;
    border-color: #414E6E;
    color: #FFFFFF;
}

QPushButton[class="subtleBtn"]:disabled {
    background-color: #161A24;
    border-color: #222736;
    color: #4F586E;
}

QPushButton[class="tabBtn"] {
    background-color: transparent;
    border: none;
    border-radius: 7px;
    color: #8894AC;
    padding: 4px 12px;
    font-weight: 600;
    font-size: 12px;
}

QPushButton[class="tabBtn"]:hover {
    color: #D2DBEE;
    background-color: #1D2231;
}

QPushButton[class="tabBtn"]:checked {
    background-color: #232B3E;
    color: #F2F6FF;
}

QProgressBar#thinProgress {
    background-color: #1B202C;
    border: none;
    border-radius: 1px;
    max-height: 2px;
    min-height: 2px;
}

QProgressBar#thinProgress::chunk {
    background-color: #5B9BFF;
    border-radius: 1px;
}

QComboBox, QSpinBox, QLineEdit {
    background-color: #1A1E2B;
    border: 1px solid #2B3347;
    border-radius: 7px;
    color: #E3E8F2;
    padding: 3px 8px;
    min-height: 22px;
}

QComboBox:hover, QSpinBox:hover, QLineEdit:hover {
    border-color: #424F70;
}

QComboBox:focus, QSpinBox:focus, QLineEdit:focus {
    border-color: #5B9BFF;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QComboBox QAbstractItemView {
    background-color: #1A1F2D;
    border: 1px solid #323C54;
    selection-background-color: #263E68;
    selection-color: #FFFFFF;
    outline: none;
}

QCheckBox {
    color: #C7D0E4;
    spacing: 6px;
}

QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border-radius: 4px;
    border: 1px solid #3B4661;
    background-color: #1A1E2B;
}

QCheckBox::indicator:checked {
    background-color: #4A85E8;
    border-color: #6CA2FF;
}

QTableWidget {
    background-color: #11141D;
    alternate-background-color: #151924;
    border: 1px solid #242B3B;
    border-radius: 9px;
    gridline-color: #1E2433;
    selection-background-color: #213455;
    selection-color: #F4F7FF;
    outline: none;
}

QTableWidget::item {
    padding: 4px 6px;
    border: none;
}

QHeaderView::section {
    background-color: #181C28;
    color: #8B97B0;
    border: none;
    border-bottom: 1px solid #252C3D;
    padding: 5px 8px;
    font-size: 11px;
    font-weight: 600;
}

QPlainTextEdit#logView {
    background-color: #0F121A;
    border: 1px solid #242B3B;
    border-radius: 9px;
    color: #C9D3E7;
    font-family: "Cascadia Mono", "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 11.5px;
    padding: 6px;
    selection-background-color: #274475;
}

QScrollBar:vertical {
    background: transparent;
    width: 7px;
    margin: 2px;
}

QScrollBar::handle:vertical {
    background: #2E364B;
    border-radius: 3px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover {
    background: #44506E;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar:horizontal {
    background: transparent;
    height: 7px;
    margin: 2px;
}

QScrollBar::handle:horizontal {
    background: #2E364B;
    border-radius: 3px;
    min-width: 24px;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}

QMenu {
    background-color: #191E2C;
    border: 1px solid #2E374E;
    border-radius: 8px;
    padding: 4px;
}

QMenu::item {
    padding: 5px 16px;
    border-radius: 5px;
}

QMenu::item:selected {
    background-color: #253B63;
    color: #FFFFFF;
}

QMenu::separator {
    height: 1px;
    background: #283044;
    margin: 4px 6px;
}

QToolTip {
    background-color: #1E2434;
    color: #E8EDF7;
    border: 1px solid #394563;
    border-radius: 6px;
    padding: 4px 8px;
}
"""


def create_app_icon(size: int = 64) -> QIcon:
    """Render a minimalist Lyrid meteor-arc icon without external image assets."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    bg_rect = QRectF(2, 2, size - 4, size - 4)
    bg_grad = QLinearGradient(0, 0, size, size)
    bg_grad.setColorAt(0.0, QColor("#1E2638"))
    bg_grad.setColorAt(1.0, QColor("#111520"))
    painter.setBrush(bg_grad)
    painter.setPen(QPen(QColor("#394B72"), max(1.5, size * 0.035)))
    painter.drawRoundedRect(bg_rect, size * 0.24, size * 0.24)

    # Meteor streak arc (Lyrid imagery)
    streak_grad = QLinearGradient(size * 0.2, size * 0.72, size * 0.78, size * 0.24)
    streak_grad.setColorAt(0.0, QColor(91, 155, 255, 45))
    streak_grad.setColorAt(0.65, QColor(115, 182, 255, 220))
    streak_grad.setColorAt(1.0, QColor("#EAF4FF"))

    pen = QPen(streak_grad, max(2.2, size * 0.085))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    path = QPainterPath()
    path.moveTo(size * 0.22, size * 0.72)
    path.quadTo(size * 0.48, size * 0.48, size * 0.74, size * 0.28)
    painter.drawPath(path)

    # Secondary subtle sound wave line
    sub_pen = QPen(QColor(110, 175, 255, 110), max(1.5, size * 0.05))
    sub_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(sub_pen)
    sub_path = QPainterPath()
    sub_path.moveTo(size * 0.34, size * 0.78)
    sub_path.quadTo(size * 0.56, size * 0.62, size * 0.78, size * 0.48)
    painter.drawPath(sub_path)

    # Star tip
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#F4F9FF"))
    r = size * 0.065
    painter.drawEllipse(QPointF(size * 0.74, size * 0.28), r, r)

    painter.end()
    return QIcon(pixmap)
