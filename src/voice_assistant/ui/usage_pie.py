"""Circular usage/context pie (donut) gauge widget, inspired by Antigravity/Claude/Codex."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget


def usage_color(ratio: float) -> QColor:
    if ratio >= 0.85:
        return QColor("#ed4245")  # red: critical
    if ratio >= 0.65:
        return QColor("#f0b232")  # amber: elevated
    return QColor("#23a55a")      # green: healthy


class UsagePieWidget(QWidget):
    """Compact donut/pie gauge showing context or usage percentage."""

    def __init__(self, size: int = 44, parent: QWidget | None = None):
        super().__init__(parent)
        self._size = size
        self._used = 0
        self._limit = 8192
        self._label = "CTX"
        self.setFixedSize(size, size)
        self.setToolTip("Context usage: 0 / 8,192 (0%)")

    @property
    def ratio(self) -> float:
        if self._limit <= 0:
            return 0.0
        return max(0.0, min(1.0, self._used / self._limit))

    def set_usage(self, used: int, limit: int, label: str = "CTX") -> None:
        self._used = max(0, int(used))
        self._limit = max(1, int(limit))
        self._label = label
        pct = int(round(self.ratio * 100))
        self.setToolTip(f"{label}: {self._used:,} / {self._limit:,} tokens ({pct}%)")
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        margin = 4.0
        rect = QRectF(margin, margin, self._size - 2 * margin, self._size - 2 * margin)

        track_pen = QPen(QColor("#404249"), 5.0)
        track_pen.setCapStyle(Qt.RoundCap)
        p.setPen(track_pen)
        p.drawEllipse(rect)

        r = self.ratio
        if r > 0:
            arc_pen = QPen(usage_color(r), 5.0)
            arc_pen.setCapStyle(Qt.RoundCap)
            p.setPen(arc_pen)
            span = int(-round(r * 360 * 16))
            p.drawArc(rect, 90 * 16, span)

        pct = int(round(r * 100))
        p.setPen(QColor("#f2f3f5"))
        font = QFont(p.font())
        font.setPointSize(max(7, self._size // 5))
        font.setBold(True)
        p.setFont(font)
        p.drawText(rect, Qt.AlignCenter, f"{pct}%")
        p.end()
