"""Tasks window: what Hermes is doing, from its real events, with controls."""
from __future__ import annotations

from datetime import datetime
from html import escape

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QPushButton, QSplitter,
    QTextBrowser, QVBoxLayout, QWidget,
)

from ..tasks.coordinator import ACTIVE, STATE_TEXT, TaskCoordinator
from . import theme

KIND_COLORS = {"error": theme.DANGER, "failed": theme.DANGER, "approval": theme.WARN, "completed": theme.ACCENT_2,
               "milestone": theme.ASSIST, "note": theme.ASSIST, "narration": theme.TEXT_DIM,
               "question": theme.WARN, "answer": theme.ACCENT_2, "operation": theme.TEXT_DIM, "cancelled": theme.WARN}


class TasksDialog(QDialog):
    def __init__(self, coordinator: TaskCoordinator, parent=None):
        super().__init__(parent)
        self.c = coordinator
        self.setWindowTitle("Background tasks (Hermes)")
        self.resize(920, 600)
        root = QVBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(lambda *_: self.show_task())
        self.detail = QTextBrowser()
        split.addWidget(self.list)
        split.addWidget(self.detail)
        split.setSizes([300, 620])
        root.addWidget(split, 1)
        self.approval = QLabel()
        self.approval.setWordWrap(True)
        self.approval.setStyleSheet(f"color: {theme.WARN};")
        root.addWidget(self.approval)
        row = QHBoxLayout()
        self.approve_btn = QPushButton("Approve once")
        self.deny_btn = QPushButton("Deny")
        self.start_btn = QPushButton("Start (approve plan)")
        self.change_btn = QPushButton("Change instructions…")
        self.ask_btn = QPushButton("Ask Hermes…")
        self.stop_btn = QPushButton("Stop task")
        self.stop_btn.setStyleSheet(f"color: {theme.DANGER};")
        close = QPushButton("Close")
        for b, fn in ((self.approve_btn, lambda: self._answer(True)), (self.deny_btn, lambda: self._answer(False)),
                      (self.start_btn, self._start), (self.change_btn, self._change), (self.ask_btn, self._ask), (self.stop_btn, self._stop),
                      (close, self.accept)):
            b.clicked.connect(fn)
            row.addWidget(b)
        row.insertStretch(6, 1)
        root.addLayout(row)
        self.note = QLabel(objectName="Dim")
        root.addWidget(self.note)
        self.refresh()
        self._live_timer = QTimer(self)
        self._live_timer.timeout.connect(self.refresh)
        self._live_timer.start(1000)

    def _task(self):
        it = self.list.currentItem()
        return self.c.tasks.get(it.data(Qt.UserRole)) if it else None

    def refresh(self) -> None:
        cur = self._task()
        self.list.blockSignals(True)
        self.list.clear()
        for t in self.c.visible():
            it = QListWidgetItem(f"{t.title}\n{STATE_TEXT[t.state]} · {t.label} · {datetime.fromtimestamp(t.created):%H:%M}")
            it.setData(Qt.UserRole, t.id)
            self.list.addItem(it)
            if cur is not None and t.id == cur.id:
                self.list.setCurrentItem(it)
        if self.list.currentItem() is None and self.list.count():
            self.list.setCurrentRow(0)
        self.list.blockSignals(False)
        self.show_task()

    def show_task(self) -> None:
        t = self._task()
        for b in (self.approve_btn, self.deny_btn, self.start_btn, self.change_btn, self.ask_btn, self.stop_btn):
            b.setEnabled(False)
        self.approval.setText("")
        if t is None:
            self.detail.setHtml("<i>No background tasks yet. Ask the assistant to build or research something.</i>")
            return
        b = t.brief
        where = escape(t.label)
        html = [f"<h3>{escape(t.title)}</h3><p><b>{STATE_TEXT[t.state]}</b> · {where}"
                + (f" · {t.tool_calls} tool calls" if t.tool_calls else "")
                + (f" · <span style='color:{theme.DANGER}'>{t.tool_errors} failed</span>" if t.tool_errors else "")
                + "</p>"]
        if t.current:
            html.append(f"<p>Doing now: <code>{escape(t.current)}</code></p>")
        if b.plan_summary:
            html.append(f"<p><b>Approach:</b> {escape(b.plan_summary)}</p>")
        html.append(f"<p><b>Objective:</b> {escape(b.objective)}</p>")
        for name, items in (("Deliverables", b.deliverables), ("Constraints", b.constraints),
                            ("How it gets checked", b.acceptance_tests)):
            if items:
                html.append(f"<p><b>{name}:</b></p><ul>" + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>")
        if t.final_text:
            html.append(f"<p><b>Hermes's report:</b><br>{escape(t.final_text).replace(chr(10), '<br>')}</p>")
        html.append("<p><b>Timeline</b> (real events from Hermes):</p>")
        for e in reversed(t.events[-80:]):
            color = KIND_COLORS.get(e.kind, theme.TEXT)
            html.append(f"<div><span style='color:{theme.TEXT_DIM}'>{datetime.fromtimestamp(e.ts):%H:%M:%S}</span> "
                        f"<span style='color:{color}'>{escape(e.text)}</span></div>")
        self.detail.setHtml("".join(html))
        if t.pending_approval:
            self.approval.setText(f"⚠ Hermes asks permission: {t.pending_approval.get('summary')}")
            self.approve_btn.setEnabled(True)
            self.deny_btn.setEnabled(True)
        self.start_btn.setEnabled(t.state == "proposed")
        self.change_btn.setEnabled(t.source == "Hermes" and t.state in ACTIVE and t.state != "stopping")
        self.ask_btn.setEnabled(t.source == "Hermes" and t.state in ("queued", "running", "waiting_approval"))
        self.stop_btn.setEnabled(t.source not in ("Quick tool", "IRC") and t.state in ("proposed", "queued", "running", "waiting_approval"))

    def _answer(self, approve: bool) -> None:
        t = self._task()
        if t:
            _, msg = self.c.answer_approval(t.id, approve)
            self.note.setText(msg)
            self.refresh()

    def _start(self) -> None:
        t = self._task()
        if t:
            self.c.approve_plan(t.id)
            self.refresh()

    def _change(self) -> None:
        t = self._task()
        if not t:
            return
        text, ok = QInputDialog.getText(self, "Change instructions", f"New instructions for '{t.title}':")
        if ok and text.strip():
            _, msg = self.c.change(t.id, text.strip())
            self.note.setText(msg)
            self.refresh()

    def _ask(self) -> None:
        t = self._task()
        if not t:
            return
        text, ok = QInputDialog.getText(self, "Ask Hermes", f"Question about '{t.title}' (answered between steps):")
        if ok and text.strip():
            _, msg = self.c.ask(t.id, text.strip())
            self.note.setText(msg)
            self.refresh()

    def _stop(self) -> None:
        t = self._task()
        if t:
            _, msg = self.c.stop(t.id)
            self.note.setText(msg)
            self.refresh()
