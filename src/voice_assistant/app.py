"""Application entry point."""
from __future__ import annotations

import logging
import logging.handlers
import sys

from .config import SettingsStore, data_dir


def setup_logging() -> None:
    log_dir = data_dir() / "logs"
    log_dir.mkdir(exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        log_dir / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=[handler, console])
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    from PySide6.QtWidgets import QApplication

    from .ui.main_window import MainWindow
    from .ui.theme import STYLESHEET

    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Local Voice Assistant")
    app.setStyleSheet(STYLESHEET)
    win = MainWindow(SettingsStore())
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
