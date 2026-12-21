"""Hermes Direct window on the laptop: your exact words to the big model (agent or model only)."""
from __future__ import annotations

import html

from PySide6.QtCore import Slot
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QTextBrowser, QVBoxLayout, QWidget)


class DirectDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.w = win
        self.setWindowTitle("Hermes Direct")
        self.resize(720, 560)
        top = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItem("Agent (Hermes, can use tools)", "agent")
        self.mode.addItem("Codex → Hermes 3520", "codex")
        self.mode.addItem("Codex → Hermes 3591", "codex3591")
        self.mode.addItem("Model only (plain chat with the 35B)", "model")
        self.new_btn = QPushButton("New chat")
        self.stop_btn = QPushButton("Stop")
        top.addWidget(QLabel("Talk to:")); top.addWidget(self.mode, 1); top.addWidget(self.new_btn); top.addWidget(self.stop_btn)
        self.view = QTextBrowser()
        self.status = QLabel("")
        self.ap_bar = QWidget()
        ap = QHBoxLayout(self.ap_bar); ap.setContentsMargins(0, 0, 0, 0)
        self.ap_text = QLabel(); self.ap_text.setWordWrap(True)
        self.ap_yes, self.ap_no = QPushButton("Approve once"), QPushButton("Deny")
        ap.addWidget(self.ap_text, 1); ap.addWidget(self.ap_no); ap.addWidget(self.ap_yes)
        self.ap_bar.hide()
        row = QHBoxLayout()
        self.input = QLineEdit(); self.input.setPlaceholderText("Your exact words go to the big model")
        self.send_btn = QPushButton("Send")
        row.addWidget(self.input, 1); row.addWidget(self.send_btn)
        opts = QHBoxLayout()
        self.mic = QCheckBox("Mic goes to Hermes Direct")
        self.aloud = QCheckBox("Read replies aloud"); self.aloud.setChecked(win.direct_read_aloud)
        opts.addWidget(self.mic); opts.addWidget(self.aloud); opts.addStretch(1)
        lay = QVBoxLayout(self)
        for x in (top,):
            lay.addLayout(x)
        lay.addWidget(self.view, 1); lay.addWidget(self.ap_bar); lay.addWidget(self.status)
        lay.addLayout(row); lay.addLayout(opts)
        self._reply_open = False

        self.mode.currentIndexChanged.connect(lambda: win.direct.set_mode(self.mode.currentData()))
        self.send_btn.clicked.connect(self.send)
        self.input.returnPressed.connect(self.send)
        self.stop_btn.clicked.connect(win.direct.stop)
        self.new_btn.clicked.connect(win.direct.new_chat)
        self.mic.toggled.connect(lambda on: setattr(win, "direct_voice", on))
        self.aloud.toggled.connect(lambda on: setattr(win, "direct_read_aloud", on))
        self.ap_yes.clicked.connect(lambda: self._answer(True))
        self.ap_no.clicked.connect(lambda: self._answer(False))
        win.direct_event.connect(self.on_event)
        self.on_event(win.direct.state())

    def send(self):
        text = self.input.text().strip()
        if not text:
            return
        err = self.w.direct.send(text)
        if err:
            self.status.setText(err)
        else:
            self.input.clear()

    def _answer(self, yes):
        self.status.setText(self.w.direct.answer_approval(yes))
        self.ap_bar.hide()

    def _append(self, html_text: str):
        self.view.moveCursor(QTextCursor.End)
        self.view.insertHtml(html_text)
        self.view.moveCursor(QTextCursor.End)

    @Slot(dict)
    def on_event(self, ev: dict):
        k = ev.get("kind")
        if k == "state":
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(max(0, self.mode.findData(ev.get("mode"))))
            self.mode.blockSignals(False)
            self.view.clear()
            for m in ev.get("history", []):
                who = "You" if m["role"] == "user" else "Hermes"
                self._append(f"<p><b>{who}:</b> {html.escape(m['content']).replace(chr(10), '<br>')}</p>")
            self._reply_open = False
            self.status.setText("Answering…" if ev.get("busy") else "")
        elif k == "user":
            self._append(f"<p><b>You:</b> {html.escape(ev.get('text', ''))}</p>")
            self.status.setText("Answering… (the agent may take a few minutes to start)" if ev.get("mode") == "agent"
                                else "Answering…")
            self._reply_open = False
        elif k == "delta":
            if not self._reply_open:
                self._append("<p><b>Hermes:</b> ")
                self._reply_open = True
            self._append(html.escape(ev.get("text", "")).replace("\n", "<br>"))
        elif k == "tool":
            self._append(f"<p style='color:gray'>· {html.escape(ev.get('text', ''))}</p>")
            self._reply_open = False
        elif k == "approval":
            self.ap_text.setText(f"Hermes asks permission: {ev.get('summary', '')}")
            self.ap_bar.show()
        elif k == "error":
            self._append(f"<p style='color:#b03030'>{html.escape(ev.get('text', ''))}</p>")
        elif k == "done":
            self.status.setText("")
            self.ap_bar.hide()
            self._reply_open = False
            self._append("<br>")
