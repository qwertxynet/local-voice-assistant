"""Models window: the models on each laptop, with Add (by name or from a .gguf file), Remove, Load/Unload."""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QProgressBar, QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from ..models.manager import HostInfo, ModelError, ModelSource, valid_name


class _Bridge(QObject):
    info = Signal(object, object)          # (page, HostInfo or error str)
    progress = Signal(object, str, object)  # (page, status, fraction)
    done = Signal(object, str)             # (page, error or "")


class _HostPage(QWidget):
    def __init__(self, source: ModelSource, bridge: _Bridge, in_use: callable):
        super().__init__()
        self.source, self.bridge, self.in_use = source, bridge, in_use
        self.busy = False
        lay = QVBoxLayout(self)
        self.summary = QLabel("Loading…", objectName="Dim")
        self.summary.setWordWrap(True)
        self.list = QListWidget()
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.hide()
        row = QHBoxLayout()
        self.add_name = QPushButton("Add by name…")
        self.add_file = QPushButton("Add from file…")
        self.load_btn = QPushButton("Load")
        self.unload_btn = QPushButton("Unload")
        self.remove_btn = QPushButton("Remove…")
        self.refresh_btn = QPushButton("Refresh")
        for b in (self.add_name, self.add_file, self.load_btn, self.unload_btn, self.remove_btn, self.refresh_btn):
            row.addWidget(b)
        lay.addWidget(self.summary)
        lay.addWidget(self.list, 1)
        lay.addWidget(self.bar)
        lay.addWidget(self.status)
        lay.addLayout(row)
        self.add_name.clicked.connect(self._add_by_name)
        self.add_file.clicked.connect(self._add_from_file)
        self.remove_btn.clicked.connect(self._remove)
        self.load_btn.clicked.connect(lambda: self._simple("Loading", lambda n: self.source.load(n, "5m")))
        self.unload_btn.clicked.connect(lambda: self._simple("Unloading", self.source.unload))
        self.refresh_btn.clicked.connect(self.refresh)

    # -- background work ----------------------------------------------------------
    def _job(self, what: str, fn) -> None:
        if self.busy:
            return
        self.busy = True
        self._set_buttons(False)
        self.status.setText(what + "…")
        self.bar.setRange(0, 0)
        self.bar.show()

        def work():
            try:
                fn(lambda s, f: self.bridge.progress.emit(self, s, f))
                self.bridge.done.emit(self, "")
            except ModelError as e:
                self.bridge.done.emit(self, str(e))
            except Exception as e:          # noqa: BLE001 - shown to the user
                self.bridge.done.emit(self, f"{type(e).__name__}: {e}")
        threading.Thread(target=work, name="models-job", daemon=True).start()

    def refresh(self) -> None:
        def work():
            try:
                self.bridge.info.emit(self, self.source.info())
            except Exception as e:          # noqa: BLE001
                self.bridge.info.emit(self, str(e))
        threading.Thread(target=work, name="models-info", daemon=True).start()

    def show_info(self, info) -> None:
        self.list.clear()
        if isinstance(info, str):
            self.summary.setText(f"Couldn't read the models on {self.source.label}: {info}")
            return
        h: HostInfo = info
        self.summary.setText(f"{self.source.label}: {len(h.models)} models · memory {h.free_ram_gb:.1f} of "
                             f"{h.total_ram_gb:.0f} GB free · disk {h.free_disk_gb:.0f} GB free")
        used = self.in_use()
        for m in h.models:
            tags = [x for x in (m.params, m.quant) if x]
            state = "kept loaded" if m.pinned else ("loaded" if m.loaded else "")
            fits = "" if m.size_gb < h.total_ram_gb * 0.9 else " · too big for this laptop's memory"
            mark = "  ◀ in use" if m.name in used else ""
            herm = (" · not set up for Hermes (memory too small)" if "Hermes" in self.source.label
                    and not m.hermes_ready else "")
            text = f"{m.name}   {m.size_gb:.1f} GB" + (f" · {' '.join(tags)}" if tags else "") + \
                   (f" · {state}" if state else "") + fits + herm + mark
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, m.name)
            self.list.addItem(item)

    def show_progress(self, status: str, fraction) -> None:
        if fraction is None:
            self.bar.setRange(0, 0)
        else:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(fraction * 1000))
        self.status.setText(status)

    def finished(self, error: str) -> None:
        self.busy = False
        self._set_buttons(True)
        self.bar.hide()
        self.status.setText(f"✗ {error}" if error else "✓ Done.")
        self.refresh()

    def _set_buttons(self, on: bool) -> None:
        for b in (self.add_name, self.add_file, self.load_btn, self.unload_btn, self.remove_btn):
            b.setEnabled(on)

    def _selected(self) -> str | None:
        it = self.list.currentItem()
        return it.data(Qt.UserRole) if it else None

    # -- actions ----------------------------------------------------------------------
    def _add_by_name(self) -> None:
        name, ok = QInputDialog.getText(self, "Add a model",
                                        f"Model name from the Ollama library, for {self.source.label}\n"
                                        "(e.g. qwen3:8b — see ollama.com/library):")
        name = name.strip()
        if ok and name:
            if not valid_name(name):
                self.status.setText(f"✗ '{name}' isn't a valid model name.")
                return
            self._job(f"Downloading {name}", lambda p: self.source.pull(name, p))

    def _add_from_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pick a model file", str(Path.home()), "GGUF models (*.gguf)")
        if not path:
            return
        default = Path(path).stem.lower().replace(" ", "-")[:60]
        name, ok = QInputDialog.getText(self, "Name the model", "Name it (letters, numbers, - . : only):", text=default)
        name = name.strip()
        if ok and name:
            if not valid_name(name):
                self.status.setText(f"✗ '{name}' isn't a valid model name.")
                return
            self._job(f"Importing {Path(path).name}", lambda p: self.source.import_file(Path(path), name, p))

    def _remove(self) -> None:
        name = self._selected()
        if not name:
            self.status.setText("Pick a model first.")
            return
        warn = "\n\nIt's in use right now; pick another model in Settings afterwards." if name in self.in_use() else ""
        if QMessageBox.question(self, "Remove model",
                                f"Delete '{name}' from {self.source.label}?\n\nIts files are deleted and can't be "
                                f"recovered; you'd have to download or import it again.{warn}") != QMessageBox.Yes:
            return
        self._job(f"Removing {name}", lambda p: self.source.remove(name))

    def _simple(self, what: str, fn) -> None:
        name = self._selected()
        if not name:
            self.status.setText("Pick a model first.")
            return
        self._job(f"{what} {name}", lambda p: fn(name))


class ModelsDialog(QDialog):
    def __init__(self, sources: list[ModelSource], in_use: callable, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Models")
        self.resize(760, 460)
        self.bridge = _Bridge()
        self.bridge.info.connect(self._on_info)
        self.bridge.progress.connect(self._on_progress)
        self.bridge.done.connect(self._on_done)
        lay = QVBoxLayout(self)
        tabs = QTabWidget()
        self.pages = [_HostPage(s, self.bridge, in_use) for s in sources]
        for p in self.pages:
            tabs.addTab(p, p.source.label)
        lay.addWidget(tabs)
        note = QLabel("Pick which model each laptop uses in Settings. Downloads and imports keep going if "
                      "you close this window.", objectName="Dim")
        note.setWordWrap(True)
        lay.addWidget(note)
        for p in self.pages:
            p.refresh()

    @Slot(object, object)
    def _on_info(self, page, info) -> None:
        page.show_info(info)

    @Slot(object, str, object)
    def _on_progress(self, page, status, fraction) -> None:
        page.show_progress(status, fraction)

    @Slot(object, str)
    def _on_done(self, page, error) -> None:
        page.finished(error)
