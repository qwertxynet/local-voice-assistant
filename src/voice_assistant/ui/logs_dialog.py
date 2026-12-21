"""Logs window on the laptop: four live tabs, Save writes the last 1,000 lines to a text file."""
from __future__ import annotations

import time

from PySide6.QtCore import Slot
from PySide6.QtWidgets import (QCheckBox, QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QTabWidget,
                               QVBoxLayout)

from ..config import data_dir
from ..logs import CHANNELS

TITLES = {"assistant": "Assistant (this laptop)", "hermes": "Hermes (worker laptop)",
          "models": "Model activity", "prompts": "Raw prompts"}


def line(entry: dict) -> str:
    return f"{time.strftime('%H:%M:%S', time.localtime(entry['t']))}  {entry['text']}"


class LogsDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.w = win
        self.setWindowTitle("Logs")
        self.resize(900, 600)
        self.tabs = QTabWidget()
        self.views: dict[str, QPlainTextEdit] = {}
        for ch in CHANNELS:
            v = QPlainTextEdit(); v.setReadOnly(True); v.setMaximumBlockCount(500)
            v.setLineWrapMode(QPlainTextEdit.NoWrap if ch != "prompts" else QPlainTextEdit.WidgetWidth)
            v.setStyleSheet("font-family: monospace; font-size: 11px;")
            self.views[ch] = v
            self.tabs.addTab(v, TITLES[ch])
            for e in win.logs.recent(ch):
                v.appendPlainText(line(e))
        self.pause = QCheckBox("Pause")
        self.clear_btn, self.save_btn = QPushButton("Clear view"), QPushButton("Save last 1,000 lines")
        self.status = QLabel("")
        row = QHBoxLayout()
        row.addWidget(self.pause); row.addWidget(self.status, 1); row.addWidget(self.clear_btn); row.addWidget(self.save_btn)
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs, 1); lay.addLayout(row)
        self.clear_btn.clicked.connect(lambda: self.current_view().clear())
        self.save_btn.clicked.connect(self.save)
        win.log_event.connect(self.on_log)

    def current_channel(self) -> str:
        return CHANNELS[self.tabs.currentIndex()]

    def current_view(self) -> QPlainTextEdit:
        return self.views[self.current_channel()]

    def save(self):
        path = self.w.logs.save(self.current_channel(), data_dir())
        self.status.setText(f"Saved to {path}")

    @Slot(str, list)
    def on_log(self, channel: str, entries: list):
        if self.pause.isChecked() or channel not in self.views:
            return
        v = self.views[channel]
        bar = v.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        for e in entries:
            v.appendPlainText(line(e))
        if at_end:
            bar.setValue(bar.maximum())
