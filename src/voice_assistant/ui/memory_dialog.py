"""Memory window: inspect, search, correct, delete and export what the assistant remembers."""
from __future__ import annotations

from html import escape
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QSplitter, QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from ..memory.store import MemoryStore, fmt_ts
from . import theme


class MemoryDialog(QDialog):
    def __init__(self, store: MemoryStore, parent=None, on_changed=lambda: None, on_forget_all=lambda: None,
                 on_turn_deleted=lambda turn_id: None):
        super().__init__(parent)
        self.store = store
        self.on_changed = on_changed
        self.on_forget_all = on_forget_all
        self.on_turn_deleted = on_turn_deleted
        self.setWindowTitle("Memory")
        self.resize(900, 640)
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self._build_transcript()
        self._build_facts()
        self._build_summaries()
        self._build_tasks()
        bottom = QHBoxLayout()
        self.stats = QLabel(objectName="Dim")
        export = QPushButton("Export transcript…")
        export.clicked.connect(self.export)
        forget = QPushButton("Forget everything…")
        forget.setStyleSheet(f"color: {theme.DANGER};")
        forget.clicked.connect(self.forget_all)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        bottom.addWidget(self.stats, 1)
        bottom.addWidget(export)
        bottom.addWidget(forget)
        bottom.addWidget(close)
        root.addLayout(bottom)
        self.refresh()

    # -- transcript tab ------------------------------------------------------------
    def _build_transcript(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.query = QLineEdit()
        self.query.setPlaceholderText("Search everything you've said (full-text)…  empty = latest")
        self.query.returnPressed.connect(self.search)
        go = QPushButton("Search")
        go.clicked.connect(self.search)
        row.addWidget(self.query, 1)
        row.addWidget(go)
        lay.addLayout(row)
        split = QSplitter(Qt.Horizontal)
        self.results = QListWidget()
        self.results.currentItemChanged.connect(lambda cur, _p: cur and self.show_turn(cur.data(Qt.UserRole), False))
        self.context = QTextBrowser()
        split.addWidget(self.results)
        split.addWidget(self.context)
        split.setSizes([380, 500])
        lay.addWidget(split, 1)
        row2 = QHBoxLayout()
        row2.addStretch(1)
        self.del_turn = QPushButton("Delete this turn")
        self.del_turn.setToolTip("Removes the turn, facts learned from it, and its summary (re-made from the rest)")
        self.del_turn.clicked.connect(self.delete_turn)
        row2.addWidget(self.del_turn)
        lay.addLayout(row2)
        self.tabs.addTab(w, "Transcript")
        self._current_turn: int | None = None

    def search(self) -> None:
        q = self.query.text().strip()
        rows = self.store.search(q, k=50) if q else list(reversed(self.store.recent_turns(20000, 60)))
        self.results.clear()
        for t in rows:
            who = "You" if t.role == "user" else "Assistant"
            it = QListWidgetItem(f"{fmt_ts(t.ts)} · {who}\n{t.content[:120]}")
            it.setData(Qt.UserRole, t.id)
            self.results.addItem(it)
        if not rows:
            self.context.setHtml("<i>No matches.</i>")

    def show_turn(self, turn_id: int, select_tab: bool = True) -> None:
        """Show a turn in context (used by the 'Recalled' links under replies)."""
        if select_tab:
            self.tabs.setCurrentIndex(0)
        self._current_turn = turn_id
        rows = self.store.turns_around(turn_id, 4, 4)
        if not any(t.id == turn_id for t in rows):
            self.context.setHtml("<i>That passage was deleted.</i>")
            return
        html = []
        for t in rows:
            who = "You" if t.role == "user" else "Assistant"
            body = escape(t.content)
            if t.interrupted and t.heard is not None:
                body = (f"{escape(t.heard)} <s style='color:{theme.TEXT_DIM}'>"
                        f"{escape(t.content[len(t.heard):])}</s> <i>(cut off)</i>")
            style = f"background:{theme.SURFACE_2}; border-left:3px solid {theme.ACCENT}; padding:4px;" \
                if t.id == turn_id else "padding:4px;"
            html.append(f"<div style='{style}'><span style='color:{theme.TEXT_DIM}'>{fmt_ts(t.ts)} · {who}"
                        f"</span><br>{body}</div><br>")
        self.context.setHtml("".join(html))

    def delete_turn(self) -> None:
        if self._current_turn is None:
            return
        if QMessageBox.question(self, "Delete turn", "Delete this turn from memory? This can't be undone.") \
                != QMessageBox.Yes:
            return
        self.store.delete_turn(self._current_turn)
        self.on_turn_deleted(self._current_turn)
        self._current_turn = None
        self.context.clear()
        self.search()
        self.refresh()

    # -- facts tab -----------------------------------------------------------------
    def _build_facts(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        note = QLabel("Things the assistant learned from what you said. It uses these in every reply.")
        note.setObjectName("Dim")
        lay.addWidget(note)
        self.facts = QListWidget()
        self.facts.itemDoubleClicked.connect(lambda _i: self.edit_fact())
        lay.addWidget(self.facts, 1)
        row = QHBoxLayout()
        for label, fn in (("Add…", self.add_fact), ("Edit…", self.edit_fact), ("Show source", self.fact_source),
                          ("Delete", self.delete_fact)):
            b = QPushButton(label)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.tabs.addTab(w, "Facts")

    def _sel_fact(self):
        it = self.facts.currentItem()
        return it.data(Qt.UserRole) if it else None

    def add_fact(self) -> None:
        text, ok = QInputDialog.getText(self, "Add fact", "Something the assistant should remember:")
        if ok and text.strip():
            self.store.add_fact("fact", text, origin="user")
            self.refresh()

    def edit_fact(self) -> None:
        f = self._sel_fact()
        if f is None:
            return
        text, ok = QInputDialog.getText(self, "Edit fact", "Fact:", text=f["text"])
        if ok and text.strip():
            self.store.update_fact(f["id"], text)
            self.refresh()

    def fact_source(self) -> None:
        f = self._sel_fact()
        if f is not None and f["source_turn"]:
            self.show_turn(f["source_turn"])

    def delete_fact(self) -> None:
        f = self._sel_fact()
        if f is not None:
            self.store.delete_fact(f["id"])
            self.refresh()

    # -- summaries & tasks -----------------------------------------------------------------
    def _build_summaries(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.sums = QListWidget()
        self.sums.setWordWrap(True)
        lay.addWidget(self.sums, 1)
        row = QHBoxLayout()
        b = QPushButton("Delete summary")
        b.setToolTip("The original turns stay in the transcript")
        b.clicked.connect(self.delete_summary)
        row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.tabs.addTab(w, "Summaries && topics")

    def delete_summary(self) -> None:
        it = self.sums.currentItem()
        if it is not None and it.data(Qt.UserRole):
            self.store.delete_summary(it.data(Qt.UserRole))
            self.refresh()

    def _build_tasks(self) -> None:
        self.task_list = QListWidget()
        self.tabs.addTab(self.task_list, "Background tasks")

    # -- common --------------------------------------------------------------------
    def refresh(self) -> None:
        self.facts.clear()
        for f in self.store.facts():
            it = QListWidgetItem(f"[{f['kind']}] {f['text']}" + ("  (edited)" if f["origin"] == "user" else ""))
            it.setData(Qt.UserRole, dict(f))
            self.facts.addItem(it)
        self.sums.clear()
        tops = self.store.topics(200)
        if tops:
            head = QListWidgetItem("Topics: " + " → ".join(t["label"] for t in tops))
            head.setData(Qt.UserRole, None)
            self.sums.addItem(head)
        for r in reversed(self.store.summaries(500)):
            it = QListWidgetItem(f"{fmt_ts(r['ts_start'])}–{fmt_ts(r['ts_end'], False)} · {r['topic'] or ''}\n{r['text']}")
            it.setData(Qt.UserRole, r["id"])
            self.sums.addItem(it)
        self.task_list.clear()
        for t in self.store.tasks():
            self.task_list.addItem(f"{t['title']} · {t['state']} · updated {fmt_ts(t['updated_at'])}")
        if self.task_list.count() == 0:
            self.task_list.addItem("No background tasks yet (Hermes arrives in Phase 5).")
        st = self.store.stats()
        self.stats.setText(f"{st['turns']} turns · {st['facts']} facts · {st['summaries']} summaries · "
                           f"{st['topics']} topics · {st['db_bytes'] / 1e6:.1f} MB")
        if self.results.count() == 0:
            self.search()
        self.on_changed()

    def export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export transcript", str(Path.home() / "conversation.md"),
                                              "Markdown (*.md)")
        if path:
            n = self.store.export_markdown(Path(path))
            QMessageBox.information(self, "Exported", f"Saved {n} turns to {path}")

    def forget_all(self) -> None:
        if QMessageBox.warning(self, "Forget everything",
                               "Delete the whole transcript, all facts, summaries and topics?\n"
                               "This can't be undone.", QMessageBox.Yes | QMessageBox.Cancel) != QMessageBox.Yes:
            return
        self.store.forget_all()
        self.on_forget_all()            # also drop the live conversation context
        self.results.clear()
        self.context.clear()
        self.refresh()
