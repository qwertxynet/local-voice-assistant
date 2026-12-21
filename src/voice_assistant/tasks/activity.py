"""Shared task records for Direct, quick tools, and runs discovered on either gateway."""
import logging
import re
import threading
import time
import uuid

from ..fasttools import redact

log = logging.getLogger(__name__)


class Activity:
    direct = None

    def visible(self, recent=50):
        with self._lock:
            rows = sorted(self.tasks.values(), key=lambda t: t.updated, reverse=True)
        return [t for t in rows if t.live] + [t for t in rows if not t.live][:recent]

    def begin_activity(self, source, text, computer, model="", run_id=None, tid=None, created=None):
        from .coordinator import Brief, Task
        title = redact(" ".join(text.split()))[:100] or source
        task = Task(id=tid or uuid.uuid4().hex[:8], request=title, brief=Brief(title=title, objective=title),
                    computer=computer, model=model, major=False, state="running", run_id=run_id,
                    source=source, created=created or time.time())
        task.current = "Starting " + source
        with self._lock:
            if run_id and any(t.run_id == run_id and t.computer == computer for t in self.tasks.values()):
                return None
            self.tasks[task.id] = task
        self._set_state(task, "running")
        self._event(task, "started", task.current, source)
        return task

    def progress(self, task, text, kind="note"):
        if not task or not task.live:
            return
        task.current = redact(text)[:240]
        task.notes.append((time.time(), task.current))
        self._event(task, kind, task.current, task.source)

    def finish_activity(self, task, reply="", error="", cancelled=False):
        if not task or not task.live:
            return
        task.pending_approval = None
        task.current = ""
        task.final_text = redact(str(error or reply))[:4000]
        state = "cancelled" if cancelled else "failed" if error else "completed"
        self._set_state(task, state)
        self._event(task, state, task.final_text[:400] or state, task.source)

    def direct_update(self, chat, kind, **data):
        if kind == "user":
            source = "Codex Direct" if chat.mode.startswith("codex") else (
                "Model chat" if chat.mode == "model" else "Hermes Direct")
            chat.task = self.begin_activity(source, data["text"], chat._computer,
                                            "Codex" if source == "Codex Direct" else "")
            return
        t = chat.task
        if not t or not t.live:
            return
        if kind == "run":
            t.run_id = data["run_id"]
            t.model = data.get("model") or ("Hermes default" if t.model == "Codex" else t.model)
            self._set_state(t, t.state)
            self.progress(t, "Hermes started on " + t.computer)
        elif kind == "model":
            t.model = data["model"]
            self.progress(t, "Waiting for " + t.model)
        elif kind == "delta":
            t.partial = (t.partial + data["text"])[-6000:]
            t._line += data["text"]
            while "\n" in t._line:
                line, t._line = t._line.split("\n", 1)
                self._on_line(t, line)
            if not t.first_step:
                t.first_step = time.time()
                self.progress(t, "Writing a reply")
        elif kind in ("info", "tool"):
            self.progress(t, data["text"])
        elif kind == "operation":
            t.tool_calls += 1
            self.progress(t, data["text"], "operation")
        elif kind == "result":
            t.tool_errors += int(data["failed"])
            self.progress(t, data["text"], "error" if data["failed"] else "result")
        elif kind == "approval":
            t.pending_approval = dict(data)
            self._set_state(t, "waiting_approval")
            self.progress(t, data["summary"], "approval")
        elif kind == "resolved" and t.pending_approval:
            t.pending_approval = None
            self._set_state(t, "running")
            self.progress(t, "Permission request resolved")
        elif kind == "finish":
            if t._line:
                self._on_line(t, t._line)
                t._line = ""
            self.finish_activity(t, data["reply"], data["error"], chat._cancel)
            chat.task = None

    def start_fast_task(self, name, args, where):
        comp = "3520" if where == "other" else "3591"
        detail = next((str(args[k]) for k in ("instruction", "app", "filename", "path", "name") if args.get(k)), "")
        task = self.begin_activity("Quick tool", f"{name} {detail}", comp, self.chat_model())
        self.progress(task, f"Running {name} on {comp}", "operation")
        return task.id

    def finish_fast_task(self, tid, name, args, result):
        task = self.tasks.get(tid)
        if not task:
            return
        task.tool_calls = 1
        ok = result.get("ok")
        task.tool_errors = int(not ok)
        summary = result.get("path") or result.get("opened") or f"{name} finished"
        self.finish_activity(task, str(summary), "" if ok else str(result.get("error") or
                             ("Confirmation needed" if result.get("needs_confirm") else "Tool failed")))

    def discover(self, line, run_id):
        computer = "3591" if line.startswith("3591") else "3520"
        worker = self.workers.get(computer)
        if not worker:
            return
        match = re.search(r"\bmodel=([^\s,]+)", line)
        model = match.group(1) if match else ""
        key = (computer, run_id)
        with self._lock:
            found = next((t for t in self.tasks.values() if t.computer == computer and t.run_id == run_id), None)
            if found:
                if model and found.live and model != found.model:
                    found.model = model
                    self.on_update(found)
                return
            if key in self._discovering or not model:
                return
            self._discovering.add(key)

        def attach():
            try:
                # Let a locally submitted run claim its ID before trying to follow it.
                time.sleep(1)
                with self._lock:
                    if any(t.run_id == run_id and t.computer == computer for t in self.tasks.values()):
                        return
                info = worker.status(run_id)
                if info.get("run_id") != run_id:
                    return
                t = self.begin_activity("Hermes", "Hermes run " + run_id[4:12], computer,
                                        model, run_id, created=float(info.get("created_at") or time.time()))
                if not t:
                    return
                if info["status"] in ("completed", "cancelled", "failed", "interrupted"):
                    self.finish_activity(t, info.get("output"), info.get("error") or (
                        "Run failed" if info["status"] == "failed" else ""),
                        info["status"] in ("cancelled", "interrupted"))
                else:
                    worker.follow(run_id, lambda ev: self._on_worker_event(t, ev))
            except Exception:
                log.warning("Unable to follow %s on %s", run_id, computer, exc_info=True)
            finally:
                with self._lock:
                    self._discovering.discard(key)
        threading.Thread(target=attach, name="discover-run", daemon=True).start()

    def crew_command(self, task, action, text):
        remote = self.crew_remote()
        if not remote or (action != "stop" and not task.model.startswith("Qwen-")):
            return "No interactive worker is available."
        result = remote.crew_command(task.id, action, text)
        if not result.get("ok"):
            return "That IRC job has ended."
        if action == "stop":
            if task.live:
                self._set_state(task, "stopping")
            return "Stop requested in IRC."
        self._event(task, "instruction" if action == "change" else "question", text, "user")
        return "Queued for the next IRC model turn."

    def sync_crew(self, entries):
        for entry in entries:
            tid = entry["id"]
            if not re.fullmatch(r"irc_[a-f0-9]{12}", tid):
                continue
            with self._lock:
                task = self.tasks.get(tid)
            if task is None:
                task = self.begin_activity("IRC", entry["title"], "3520", entry["model"], tid=tid,
                                           created=entry["started"])
            if not task.live:
                continue
            task.partial = redact(entry.get("partial", ""))[-6000:]
            if entry.get("done"):
                self.finish_activity(task, entry["result"], entry.get("error"), entry.get("cancelled", False))
            elif time.time() - entry["started"] > 600:
                self.finish_activity(task, error="Lost contact with the IRC runner")
            elif not task.notes:
                self.progress(task, "Running in #voice-lab")
