"""Phone dialog: the phone address, pairing codes, and paired phones (with Revoke)."""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
                               QVBoxLayout)

from ..phone.hub import tailscale_info


class PhoneDialog(QDialog):
    _info = Signal(object)

    def __init__(self, link, parent=None, info_fn=tailscale_info):
        super().__init__(parent)
        self.link = link
        self.setWindowTitle("Phone")
        self.resize(520, 520)
        v = QVBoxLayout(self)
        v.addWidget(QLabel("<b>Use the assistant from your phone</b>"))
        self.addr = QLabel("Finding this laptop's Tailscale address…", objectName="Dim")
        self.addr.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.addr.setWordWrap(True)
        v.addWidget(self.addr)
        steps = QLabel("1. On the phone, with Tailscale on, open the address above in Chrome.\n"
                       "2. Tap Pair a phone here and type the code on the phone.\n"
                       "3. In Chrome's menu, tap Add to Home screen.")
        steps.setWordWrap(True)
        v.addWidget(steps)

        row = QHBoxLayout()
        self.pair_btn = QPushButton("Pair a phone")
        self.code = QLabel("", objectName="Title")
        self.code.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.left = QLabel("", objectName="Dim")
        row.addWidget(self.pair_btn)
        row.addSpacing(12)
        row.addWidget(self.code)
        row.addWidget(self.left)
        row.addStretch(1)
        v.addLayout(row)

        v.addWidget(QLabel("<b>Paired phones</b>"))
        self.list = QListWidget()
        v.addWidget(self.list, 1)
        row2 = QHBoxLayout()
        self.revoke_btn = QPushButton("Revoke")
        self.revoke_btn.setToolTip("Remove this phone: it's disconnected now and needs a new code to come back")
        close = QPushButton("Close")
        row2.addWidget(self.revoke_btn)
        row2.addStretch(1)
        row2.addWidget(close)
        v.addLayout(row2)

        self.pair_btn.clicked.connect(self.new_code)
        self.revoke_btn.clicked.connect(self.revoke)
        close.clicked.connect(self.accept)
        self.link.clients_changed.connect(self.refresh)
        self._info.connect(self._show_info)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(1000)
        self.refresh()
        threading.Thread(target=lambda: self._info.emit(info_fn()), daemon=True).start()

    def _show_info(self, info: dict) -> None:
        if not info.get("dns"):
            self.addr.setText("Tailscale isn't running on this laptop, so phones can't reach it.")
            return
        text = f"Address: https://{info['dns']}"
        if not info.get("https"):
            text += ("\n⚠ HTTPS certificates are off for your tailnet. Turn them on at "
                     "login.tailscale.com › DNS › HTTPS Certificates (phones need HTTPS for the mic).")
        self.addr.setText(text)

    def new_code(self) -> None:
        code = self.link.book.new_code()
        self.code.setText(f"{code[:3]} {code[3:]}")
        self._tick()

    def _tick(self) -> None:
        left = self.link.book.code_left_s()
        if left <= 0:
            self.code.setText("")
            self.left.setText("")
        else:
            self.left.setText(f"valid {left // 60}:{left % 60:02d}")
        if left == 0 and self.code.text() == "" and self.list.count() != len(self.link.book.list()):
            self.refresh()   # a phone just paired

    def refresh(self) -> None:
        self.list.clear()
        online = set()
        for c in self.link.hub.clients.values():
            online.add(c.device_id)
        for d in self.link.book.list():
            seen = time.strftime("%b %d %H:%M", time.localtime(d.last_seen)) if d.last_seen else "never"
            item = QListWidgetItem(f"{d.name}  ·  {'connected' if d.id in online else 'last seen ' + seen}"
                                   f"  ·  paired {time.strftime('%b %d', time.localtime(d.created))}")
            item.setData(Qt.UserRole, d.id)
            self.list.addItem(item)
        self.revoke_btn.setEnabled(self.list.count() > 0)

    def revoke(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        self.link.hub.revoke(item.data(Qt.UserRole))
        self.refresh()
