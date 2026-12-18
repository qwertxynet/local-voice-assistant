"""Connects the phone app to the main window: same conversation, same voice core.

- The phone's mic becomes the listening pipeline's source while the phone is listening;
  tapping the laptop's mic takes it back.
- Speech plays only on the device you're using: the last one you talked or typed on.
- Everything the laptop window shows (your words, replies, notices, Hermes tasks) is mirrored
  to the phone, and the phone's buttons call the same code as the laptop's.
"""
from __future__ import annotations

import logging
import threading
import time

from PySide6.QtCore import QObject, Signal, Slot

from ..config import data_dir
from ..phone.audio import PhoneSink, PhoneSource, RoutingSink
from ..phone.hub import PhoneHub
from ..phone.pairing import PairingBook

log = logging.getLogger(__name__)


def task_view(t) -> dict:
    return {
        "id": t.id, "title": t.title, "state": t.state, "updated": t.updated,
        "current": t.current, "final": t.final_text[:2000],
        "notes": [{"t": ts, "text": n} for ts, n in t.notes[-8:]],
        "approval": (t.pending_approval or {}).get("summary") if t.pending_approval else None,
        "mailbox": [{"id": q.id, "q": q.text, "a": q.answer} for q in t.mailbox[-5:]],
        "refused": t.refused[-3:],
    }


class PhoneLink(QObject):
    command = Signal(str, object)        # (client id, message) from the hub thread
    clients_changed = Signal()
    notice = Signal(str)

    def __init__(self, window, hub_factory=None, book_path=None):
        super().__init__(window)
        self.w = window
        s = window.settings.phone
        self.source = PhoneSource()
        self.book = PairingBook(book_path or (data_dir() / "phone_devices.json"))
        self.sink = PhoneSink(send=lambda b: self.hub.send_audio(b), on_flush=lambda: self.hub.send_flush())
        self.routing: RoutingSink | None = None
        self.mic_route = "laptop"
        self._tasks: list[dict] = []
        self._state = {"listen": "idle", "assist": "ready"}
        make = hub_factory or PhoneHub
        self.hub = make(self.book, port=s.port, require_tailscale=s.require_tailscale,
                        allowed_login=s.allowed_login, on_command=self.command.emit,
                        on_audio=lambda cid, b: self.source.feed(b), snapshot=self.snapshot,
                        on_clients=self.clients_changed.emit)
        self.command.connect(self._on_command)
        self.started = self.hub.start()
        self.error = None if self.started else self.hub.error

    def attach_speaker(self, speaker) -> None:
        """Put the phone next to the laptop speaker: one RoutingSink in front of both."""
        if speaker is None or not hasattr(speaker, "sink"):
            return
        self.routing = RoutingSink(speaker.sink, self.sink)
        speaker.sink = self.routing
        self.sink.start()

    def close(self) -> None:
        self.hub.close()

    # -- audio route ------------------------------------------------------------------
    def make_source(self, settings):
        from ..pipeline import _default_source_factory
        return self.source if self.mic_route == "phone" else _default_source_factory(settings)

    def use_device(self, device: str) -> None:
        """Speech follows the device you last talked or typed on."""
        if self.routing is not None:
            self.routing.set_route(device)
        self._push_state()

    def phone_listen(self, on: bool) -> None:
        p = self.w.pipeline

        def work():
            if on:
                if p.running:
                    p.stop(timeout=5)
                self.mic_route = "phone"
                self.use_device("phone")
                p.update_settings(self.w.settings)
                p.start()
            else:
                if self.mic_route == "phone" and p.running:
                    p.stop(timeout=5)
                self.mic_route = "laptop"
            self._push_state()
        threading.Thread(target=work, name="phone-listen", daemon=True).start()

    # -- phone -> app -------------------------------------------------------------------
    @Slot(str, object)
    def _on_command(self, cid: str, m: dict) -> None:
        kind = m.get("type")
        w = self.w
        if kind == "listen":
            self.phone_listen(bool(m.get("on")))
        elif kind == "text":
            text = str(m.get("text", "")).strip()[:2000]
            if text:
                self.use_device("phone")
                w.transcript.add_user_text(text)
                self.emit({"type": "user", "id": f"t{time.time_ns()}", "text": text, "final": True})
                if w.summarizer:
                    w.summarizer.activity()
                w.turns.typed(text)
        elif kind == "stop":
            w.turns.stop_all()
        elif kind in ("approve", "ask", "start_task", "stop_task"):
            self._task_command(kind, m)
        elif kind == "gone":
            if self.hub.active in (None, cid) and self.mic_route == "phone":
                self.phone_listen(False)
            if self.hub.active in (None, cid):
                self.use_device("laptop")
        elif kind == "hello":
            pass

    def _task_command(self, kind: str, m: dict) -> None:
        c = self.w.coordinator
        if c is None:
            self.emit({"type": "system", "text": "Background tasks are off on the laptop."})
            return
        ref = str(m.get("task") or "") or None

        def work():
            try:
                if kind == "approve":
                    task, msg = c.answer_approval(ref, bool(m.get("yes")))
                elif kind == "ask":
                    task, msg = c.ask(ref, str(m.get("question", "")).strip()[:500])
                elif kind == "start_task":
                    task = c.approve_plan(ref)
                    msg = "Started." if task else "There's no plan waiting to start."
                else:
                    task, msg = c.stop(ref)
            except Exception as e:  # noqa: BLE001
                msg = f"That didn't work: {e}"
            self.notice.emit(f"📱 {msg}")
        threading.Thread(target=work, name="phone-task-cmd", daemon=True).start()

    # -- app -> phone ---------------------------------------------------------------------
    def emit(self, event: dict) -> None:
        self.hub.emit(event)

    def set_state(self, **kw) -> None:
        if kw.get("listen") == "error" and self.mic_route == "phone":
            self.mic_route = "laptop"          # the phone's listening failed: tell it to let go of the mic
        self._state.update(kw)
        self._push_state()

    def _push_state(self) -> None:
        self.hub.emit({"type": "state", **self._state, "speaker": self.routing.route if self.routing else "laptop",
                       "phone_listening": self.mic_route == "phone"})

    def tasks_changed(self) -> None:
        c = self.w.coordinator
        if c is None:
            return
        self._tasks = [task_view(t) for t in sorted(c.tasks.values(), key=lambda t: t.created, reverse=True)[:10]]
        self.emit({"type": "tasks", "tasks": self._tasks})

    def snapshot(self) -> dict:
        """Sent to a phone when it connects (hub thread: plain reads only)."""
        hist = [t for t in list(getattr(self.w.agent, "history", []))[-30:] if t.role in ("user", "assistant")]
        return {"conversation": [{"role": t.role, "text": t.content.replace(" [cut off]", ""),
                                  "cut": bool(getattr(t, "interrupted", False))} for t in hist],
                "tasks": self._tasks, "state": {**self._state,
                                                "speaker": self.routing.route if self.routing else "laptop",
                                                "phone_listening": self.mic_route == "phone"},
                "tasks_on": self.w.coordinator is not None}
