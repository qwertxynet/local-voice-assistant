"""Connects the phone app to the main window: same conversation, same voice core.

- The phone's mic becomes the listening pipeline's source while the phone is listening;
  tapping the laptop's mic takes it back.
- Speech plays only on the device you're using: the last one you talked or typed on.
- Everything the laptop window shows (your words, replies, notices, Hermes tasks) is mirrored
  to the phone, and the phone's buttons call the same code as the laptop's.
"""
from __future__ import annotations

import base64
import logging
import secrets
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
        "computer": getattr(t, "computer", "3520"),
        "current": t.current, "final": t.final_text[:2000],
        "label": t.label, "source": t.source, "model": t.model,
        "can_ask": t.source == "Hermes", "can_stop": t.source != "Quick tool",
        "notes": [{"t": ts, "text": n} for ts, n in t.notes[-8:]],
        "approval": (t.pending_approval or {}).get("summary") if t.pending_approval else None,
        "mailbox": [{"id": q.id, "q": q.text, "a": q.answer} for q in t.mailbox[-5:]],
        "refused": t.refused[-3:],
        "plan": plan_view(t) if t.source == "Hermes" else None,
    }


def plan_view(t) -> dict:
    """The plan as Hermes got it (from the task's brief), for the Tasks tab's Plan section."""
    b = t.brief
    return {"approach": b.plan_summary or "", "objective": b.objective or "",
            "deliverables": list(b.deliverables), "constraints": list(b.constraints),
            "checks": list(b.acceptance_tests), "model": t.model or "", "effort": t.effort or ""}


class PhoneLink(QObject):
    command = Signal(str, object)        # (client id, message) from the hub thread
    photo_received = Signal(str, object, str, str)  # (device id, bytes, mime, caption)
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
        self._dictating = threading.Lock()
        self._tasks: list[dict] = []
        self._state = {"listen": "idle", "assist": "ready"}
        make = hub_factory or PhoneHub
        self.hub = make(self.book, port=s.port, require_tailscale=s.require_tailscale,
                        allowed_login=s.allowed_login, on_command=self.command.emit,
                        on_audio=lambda cid, b: self.source.feed(b), snapshot=self.snapshot,
                        on_clients=self.clients_changed.emit, on_photo=self.photo_received.emit)
        self.command.connect(self._on_command)
        self.photo_received.connect(self._on_photo)
        self._logs_on = False
        self._direct_mode = "agent"
        self._log_buf: dict[str, list] = {}
        self._log_lock = threading.Lock()
        self._log_timer = None
        if getattr(window, "logs", None) is not None:
            window.logs.subscribe(self._forward_logs)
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

    @Slot(str, object, str, str)
    def _on_photo(self, _dev_id: str, data: bytes, mime: str, caption: str) -> None:
        w = self.w
        ext = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}.get(mime, "jpg")
        photos_dir = data_dir() / "phone_photos"
        photos_dir.mkdir(parents=True, exist_ok=True)
        photo_path = photos_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{secrets.token_hex(4)}.{ext}"
        photo_path.write_bytes(data)
        b64 = base64.b64encode(data).decode("ascii")
        self.use_device("phone")
        label = f"📷 {caption}"
        w.transcript.add_user_text(label)
        self.emit({"type": "user", "id": f"p{time.time_ns()}", "text": label, "final": True})
        if w.summarizer:
            w.summarizer.activity()
        w.turns.typed(caption, images=[b64])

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
        elif kind == "task_voice":
            tid, audio = m.get("task"), m.get("audio")
            if not isinstance(tid, str) or not w.coordinator or tid not in w.coordinator.tasks:
                return
            if not isinstance(audio, str) or not 1 <= len(audio) <= 854000:
                return
            if w.pipeline.running or not self._dictating.acquire(blocking=False):
                self.hub.reply(cid, {"type":"task_voice", "task":tid, "error":"Speech recognizer busy. Pause the Talk mic first."})
                return

            def transcribe():
                reply = {"type":"task_voice", "task":tid}
                try:
                    import numpy as np
                    pcm = np.frombuffer(base64.b64decode(audio, validate=True), dtype="<i2")
                    result = w.pipeline._ensure_engine().transcribe(pcm.astype(np.float32) / 32768, final=True)
                    reply["text"] = result.text.strip()[:400]
                except Exception:
                    log.exception("Task dictation failed")
                    reply["error"] = "Dictation failed. Try again or type your message."
                finally:
                    self._dictating.release()
                self.hub.reply(cid, reply)
            threading.Thread(target=transcribe, name="task-dictation", daemon=True).start()
        elif kind in ("task_detail", "task_message"):
            from ..tasks.console import console_snapshot, command
            tid = m.get("task")
            c = w.coordinator
            if not c or not isinstance(tid, str) or len(tid) > 80:
                return
            if kind == "task_detail":
                self.hub.reply(cid, console_snapshot(c, tid))
                return

            def dispatch():
                text = m.get("text", "")
                action = m.get("action")
                try:
                    message = command(c, tid, action, text)
                except Exception:
                    log.exception("Task command failed")
                    message = "Worker unavailable. Please retry."
                self.hub.reply(cid, {"type": "task_receipt", "task": tid, "message": message,
                                     "text": text if isinstance(text, str) else "",
                                     "accepted": message.startswith(("Sent ", "Question ", "Updated ", "Queued ", "Instruction queued"))})
            threading.Thread(target=dispatch, name="task-message", daemon=True).start()
        elif kind in ("approve", "ask", "start_task", "stop_task"):
            self._task_command(kind, m)
        elif kind == "get_models":
            self.send_models()
        elif kind == "set_advisor":
            enabled = m.get("enabled")
            if type(enabled) is not bool:
                return
            target = m.get("computer", "3520")
            if target not in ("3591", "3520"):
                return
            local = target == "3591"
            config = w.settings.worker_local if local else w.settings.worker
            previous = config.advisor_enabled
            config.advisor_enabled = enabled
            try:
                w.store.save(w.settings)
            except OSError:
                config.advisor_enabled = previous
                self.emit({"type": "advisor", "computer": target, "enabled": previous, "message": "Could not save. Try again."})
                return
            if not enabled and w.direct.mode == ("codex3591" if local else "codex"):
                w.direct.set_mode("agent")
            self.emit({"type": "advisor", "computer": target, "enabled": enabled,
                       "message": f"Codex enabled for {target}." if enabled else f"Codex off for {target}."})
        elif kind == "set_models":
            msg = w.set_models(chat_model=str(m["chat"])[:200] if m.get("chat") else None,
                               hermes_model=str(m["hermes"])[:200] if "hermes" in m else None,
                               local_hermes_model=str(m["hermes_local"])[:200] if "hermes_local" in m else None,
                               hermes_effort=str(m["effort"]) if m.get("effort", None) is not None
                               and str(m["effort"]) in ("", "none", "minimal", "low", "medium", "high", "xhigh")
                               else None)
            self.notice.emit(f"📱 {msg}")
            self.send_models(msg)
        elif kind == "gone":
            if self.hub.active in (None, cid) and self.mic_route == "phone":
                self.phone_listen(False)
            if self.hub.active in (None, cid):
                self.use_device("laptop")
        elif kind == "hello":
            pass
        elif kind.startswith("direct_") or kind == "get_direct":
            self._direct_command(kind, m)
        elif kind == "logs_sub":
            self._logs_on = bool(m.get("on"))
            if self._logs_on:
                from ..logs import CHANNELS
                self.emit({"type": "logs", "backlog": True,
                           "channels": {c: w.logs.recent(c, 500) for c in CHANNELS}})
        elif kind == "logs_save":
            from ..logs import CHANNELS, FILES
            ch = str(m.get("channel", ""))
            if ch in CHANNELS:
                path = w.logs.save(ch, data_dir())
                self.emit({"type": "log_file", "name": FILES[ch], "text": path.read_text(encoding="utf-8"),
                           "message": f"Saved {FILES[ch]} on the laptop too."})

    def _direct_command(self, kind: str, m: dict) -> None:
        d = self.w.direct
        if kind == "direct_send":
            self.use_device("phone")
            text = str(m.get("text", ""))[:4000]
            if self._direct_mode == "antigravity":
                self._ask_antigravity(text)
                return
            err = d.send(text)
            if err:
                self.emit({"type": "direct", "kind": "error", "text": err})
        elif kind == "direct_mode":
            mode = str(m.get("mode", ""))
            self._direct_mode = mode or "agent"
            if mode != "antigravity":
                d.set_mode(mode)
            else:
                self.emit({"type": "direct", "kind": "state", "mode": "antigravity", "history": [], "busy": False})
        elif kind == "direct_new":
            d.new_chat()
        elif kind == "direct_stop":
            d.stop()
        elif kind == "direct_approve":
            self.emit({"type": "direct", "kind": "info", "text": d.answer_approval(bool(m.get("yes")))})
        elif kind == "direct_voice":
            self.w.direct_voice = bool(m.get("on"))
        elif kind == "direct_aloud":
            self.w.direct_read_aloud = bool(m.get("on"))
        if kind in ("get_direct", "direct_voice", "direct_aloud"):
            st = d.state()
            st.update(voice=self.w.direct_voice, aloud=self.w.direct_read_aloud)
            self.emit(st)

    def _ask_antigravity(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self.emit({"type": "direct", "kind": "user", "mode": "antigravity", "text": text})

        def work():
            try:
                from ..antigravity_bridge import ask
                reply = ask(text)
                self.emit({"type": "direct", "kind": "delta", "mode": "antigravity", "text": reply})
                self.emit({"type": "direct", "kind": "done", "mode": "antigravity"})
                if getattr(self.w, "direct_read_aloud", False) and getattr(self.w, "turns", None) is not None:
                    self.w.turns.say(reply)
            except Exception as exc:  # noqa: BLE001
                self.emit({"type": "direct", "kind": "error", "mode": "antigravity", "text": str(exc)})
                self.emit({"type": "direct", "kind": "done", "mode": "antigravity"})

        threading.Thread(target=work, name="antigravity-phone", daemon=True).start()

    def _forward_logs(self, channel: str, entries: list) -> None:
        """Live log lines to the phone, batched every 0.4 s, only while its Logs view is open."""
        if not self._logs_on:
            return
        with self._log_lock:
            self._log_buf.setdefault(channel, []).extend(entries)
            if self._log_timer is not None:
                return

            def flush():
                with self._log_lock:
                    buf, self._log_buf, self._log_timer = self._log_buf, {}, None
                if buf:
                    self.emit({"type": "logs", "channels": buf})
            self._log_timer = threading.Timer(0.4, flush)
            self._log_timer.daemon = True
            self._log_timer.start()

    def send_models(self, message: str = "") -> None:
        """Both laptops' model lists and the current choices, read off the UI thread."""
        w = self.w
        cur_chat, cur_hermes, effort = (w.settings.assistant.model, w.settings.worker.hermes_model,
                                        w.settings.worker.hermes_effort)
        self.emit({"type": "advisor", "computer": "3591", "enabled": w.settings.worker_local.advisor_enabled})
        self.emit({"type": "advisor", "computer": "3520", "enabled": w.settings.worker.advisor_enabled})
        sources = w.model_sources()
        local_on = bool(w.coordinator and "3591" in w.coordinator.workers)
        cur_local = w.settings.worker_local.hermes_model

        def work():
            out = {"type": "models", "effort": effort, "message": message,
                   "chat": {"current": cur_chat, "options": []}, "hermes": {"current": cur_hermes, "options": []}}
            if local_on:
                out["hermes_local"] = {"current": cur_local, "options": []}
            try:
                out["chat"]["options"] = [m.name for m in sources[0].info().models]
                if local_on:
                    out["hermes_local"]["options"] = list(out["chat"]["options"])
            except Exception as e:  # noqa: BLE001
                out["chat"]["error"] = str(e)
            if len(sources) > 1:
                try:
                    hm = sources[1].info().models
                    out["hermes"]["options"] = [m.name for m in hm]
                    out["hermes"]["unready"] = [m.name for m in hm if not m.hermes_ready]
                except Exception as e:  # noqa: BLE001
                    out["hermes"]["error"] = str(e)
            else:
                out["hermes"]["error"] = "its model service isn't set up, so only Hermes's default is available."
            self.emit(out)
        threading.Thread(target=work, name="phone-models", daemon=True).start()

    def _task_command(self, kind: str, m: dict) -> None:
        c = self.w.coordinator
        if c is None:
            self.emit({"type": "system", "text": "Background tasks are off on the laptop."})
            return
        ref = str(m.get("task") or "") or None
        if hasattr(c, "find") and (not ref or ref not in c.tasks):
            self.emit({"type": "system", "text": "That task is no longer available."})
            return
        log.info("phone button: %s on task %s", kind, ref)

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
        self._tasks = [task_view(t) for t in c.visible()]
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
