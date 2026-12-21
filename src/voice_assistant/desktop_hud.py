"""Frameless, click-through, always-on-top HUD overlay for live desktop control feedback."""
from __future__ import annotations

import sys
import threading
from PySide6.QtCore import Qt, QTimer, Signal, QObject
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget


class _Bus(QObject):
    update_text = Signal(str)
    close_now = Signal()


class HudWindow(QWidget):
    def __init__(self, title: str):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowStaysOnTopHint
            | Qt.FramelessWindowHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)

        self.lbl = QLabel(f"🤖 {title}\nInitializing Freefall vision...")
        self.lbl.setFont(QFont("Sans Serif", 10, QFont.Bold))
        self.lbl.setStyleSheet(
            "QLabel {"
            "  background-color: rgba(18, 22, 30, 225);"
            "  color: #7dd3fc;"
            "  border: 1px solid #38bdf8;"
            "  border-radius: 10px;"
            "  padding: 10px 16px;"
            "}"
        )
        layout.addWidget(self.lbl)
        self.adjustSize()

        screen = QApplication.primaryScreen().availableGeometry()
        x = screen.x() + (screen.width() - self.width()) // 2
        y = screen.y() + 14
        self.move(x, y)

    def set_status(self, text: str) -> None:
        self.lbl.setText(text)
        self.adjustSize()
        screen = QApplication.primaryScreen().availableGeometry()
        x = screen.x() + (screen.width() - self.width()) // 2
        self.move(x, screen.y() + 14)


def main() -> None:
    title = sys.argv[1] if len(sys.argv) > 1 else "Desktop Control"
    app = QApplication(sys.argv)
    bus = _Bus()
    win = HudWindow(title)
    bus.update_text.connect(win.set_status)
    bus.close_now.connect(app.quit)
    win.show()

    def _reader() -> None:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            if line == "__QUIT__":
                break
            bus.update_text.emit(f"🤖 {title}\n{line[:140]}")
        bus.close_now.emit()

    threading.Thread(target=_reader, daemon=True).start()
    # Hard safety auto-close after 120s
    QTimer.singleShot(120_000, app.quit)
    app.exec()


if __name__ == "__main__":
    main()
