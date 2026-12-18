"""Task coordinator: the small model's project-management desk for Hermes.

* ``delegate``: the small model hands over a request. A structured brief is written
  (objective, constraints, deliverables, context, acceptance tests). Major jobs wait
  for the user's approval of the plan; small ones start at once.
* Progress is only what Hermes actually reports (tool calls, results, messages,
  approvals, errors, the final answer); no invented percentages.
* ``stop`` cancels a task. Hermes stops at its next safe point: a step already
  running (for example a terminal command) finishes first, and the coordinator says so.
  Silencing the voice never touches tasks.
* Consequential actions: Hermes's own approval gate stops and asks; the request is
  passed to the user, and the answer goes back. Nothing is auto-approved.
"""
from __future__ import annotations

import uuid
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .worker import TERMINAL_EVENTS, Worker, WorkerError

log = logging.getLogger(__name__)

PROPOSED, QUEUED, RUNNING, WAITING, STOPPING = "proposed", "queued", "running", "waiting_approval", "stopping"
COMPLETED, FAILED, CANCELLED = "completed", "failed", "cancelled"
ACTIVE = (PROPOSED, QUEUED, RUNNING, WAITING, STOPPING)
STATE_TEXT = {PROPOSED: "waiting for the user to approve the plan", QUEUED: "queued", RUNNING: "running",
              WAITING: "waiting for the user's permission", STOPPING: "stopping", COMPLETED: "completed",
              FAILED: "failed", CANCELLED: "cancelled"}

WORKER_RULES = """You are working on a task delegated by the user's voice assistant.
Work in a loop: build, then test, diagnose failures, fix, and retest until every acceptance test passes,
or until you hit a genuine blocker or have tried 5 different approaches. Change approach when something keeps failing.
Never claim something works without having run it. Never weaken or delete tests to make them pass.
Ask for approval before consequential actions: deleting files outside your work folder, publishing or deploying,
sending messages, spending money, or changing accounts or system settings.
If an action is denied or its approval times out, do not try another way to do the same thing
(another command, a script, a different tool). Treat it as a blocker: say what you couldn't do and why, and continue
only with work that doesn't need it.
Put new work in its own folder under the current directory unless told otherwise.
Before EVERY step (every tool call), first write one short line: "NOTE: <what you're about to do> - because <why>",
for example "NOTE: Running the tests again - because the last run crashed on import." The user hears these notes.
Messages starting "MAILBOX q<number>:" are questions from the user. Answer each one first, in one or two
sentences, on a single line starting "ANSWER q<number>:", then carry on with the task. Answer only from what you
have actually seen or done; if you don't know yet, say so. End with: what you did, where the results are,
which tests you ran and their results, and anything left open."""


@dataclass
class Brief:
    title: str
    objective: str
    constraints: list[str] = field(default_factory=list)
    deliverables: list[str] = field(default_factory=list)
    context: str = ""
    acceptance_tests: list[str] = field(default_factory=list)
    plan_summary: str = ""

    def prompt(self) -> str:
        def block(name, items):
            return f"\n{name}:\n" + "\n".join(f"- {i}" for i in items) if items else ""
        return (f"Task: {self.title}\n\nObjective:\n{self.objective}"
                + block("Constraints", self.constraints) + block("Deliverables", self.deliverables)
                + (f"\n\nContext:\n{self.context}" if self.context else "")
                + block("Acceptance tests (all must pass)", self.acceptance_tests))


@dataclass
class TaskEvent:
    ts: float
    kind: str        # started|operation|result|message|approval|milestone|error|completed|failed|cancelled|note
    text: str


@dataclass
class Question:
    id: int
    text: str
    asked: float = field(default_factory=time.time)
    sent: bool = False
    answer: str | None = None
    answered: float | None = None


_NOTE = re.compile(r"^\W*NOTE\W*:\s*(.+)$", re.I)
_ANSWER = re.compile(r"^\W*ANSWER\W*q?(\d+)\W*:\s*(.+)$", re.I)


@dataclass
class Task:
    id: str
    request: str
    brief: Brief
    major: bool
    state: str = PROPOSED
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    run_id: str | None = None
    current: str = ""                 # operation in progress right now (a tool call)
    events: list[TaskEvent] = field(default_factory=list)
    final_text: str = ""
    tool_calls: int = 0
    tool_errors: int = 0
    pending_approval: dict | None = None
    refused: list[str] = field(default_factory=list)   # what the user denied on this task
    notes: list[tuple[float, str]] = field(default_factory=list)   # Hermes's step notes, (time, text)
    mailbox: list[Question] = field(default_factory=list)
    _line: str = ""                   # partial line of streamed text
    _text: list[str] = field(default_factory=list)

    @property
    def title(self) -> str:
        return self.brief.title


Announce = Callable[[Task, str, str], None]   # (task, text, importance: high|normal)


class TaskCoordinator:
    def __init__(self, worker: Worker | None, brief_writer: Callable[[str, str], Brief],
                 store=None, on_update: Callable[[Task], None] = lambda t: None,
                 announce: Announce = lambda t, text, imp: None):
        self.worker = worker
        self.brief_writer = brief_writer
        self.store = store                     # MemoryStore (task memory), optional
        self.on_update = on_update
        self.announce = announce
        self.tasks: dict[str, Task] = {}
        self._lock = threading.RLock()

    # -- lookup ---------------------------------------------------------------------
    def find(self, ref: str | None) -> Task | None:
        with self._lock:
            tasks = list(self.tasks.values())
        if not tasks:
            return None
        if not ref:
            active = [t for t in tasks if t.state in ACTIVE]
            return (active or tasks)[-1]
        ref_l = ref.lower().strip()
        for t in tasks:
            if t.id == ref_l:
                return t
        words = set(re.findall(r"\w+", ref_l)) - {"the", "a", "task", "hermes", "my"}
        scored = sorted(((len(words & set(re.findall(r"\w+", t.title.lower() + " " + t.request.lower()))),
                          t.state in ACTIVE, t.created, t) for t in tasks), key=lambda x: x[:3])
        best = scored[-1]
        return best[3] if best[0] > 0 else ([t for t in tasks if t.state in ACTIVE] or [None])[-1]

    def active(self) -> list[Task]:
        with self._lock:
            return [t for t in self.tasks.values() if t.state in ACTIVE]

    # -- actions (called from the conversation's tools) ------------------------------
    def delegate(self, request: str, major: bool, context: str = "") -> Task:
        brief = self.brief_writer(request, context)
        task = Task(id=uuid.uuid4().hex[:6], request=request, brief=brief, major=major)
        with self._lock:
            self.tasks[task.id] = task
        self._event(task, "note", f"Brief written: {brief.title}")
        if major:
            self._set_state(task, PROPOSED)
        else:
            self._submit(task)
        return task

    def approve_plan(self, ref: str | None) -> Task | None:
        task = self.find(ref)
        if task is None or task.state != PROPOSED:
            return task
        self._submit(task)
        return task

    def stop(self, ref: str | None) -> tuple[Task | None, str]:
        task = self.find(ref)
        if task is None:
            return None, "There is no such task."
        if task.state == PROPOSED:
            self._set_state(task, CANCELLED)
            self._event(task, "cancelled", "Cancelled before it started.")
            return task, "Cancelled; it had not started."
        if task.state not in (QUEUED, RUNNING, WAITING):
            return task, f"Nothing to stop: it is {STATE_TEXT[task.state]}."
        try:
            self.worker.stop(task.run_id)
        except WorkerError as e:
            self._event(task, "error", f"Stop request failed: {e}")
            return task, f"I couldn't reach Hermes to stop it: {e}"
        self._set_state(task, STOPPING)
        if task.current:
            msg = (f"Stop requested. Hermes is in the middle of {task.current}; that step finishes first, "
                   "then it stops.")
        else:
            msg = "Stop requested; Hermes stops at its next safe point."
        self._event(task, "note", msg)
        return task, msg

    def change(self, ref: str | None, instructions: str) -> tuple[Task | None, str]:
        task = self.find(ref)
        if task is None:
            return None, "There is no such task."
        if task.state == PROPOSED:
            task.brief.constraints.append(instructions)
            task.request += f" (Change: {instructions})"
            self._event(task, "note", f"Plan changed before starting: {instructions}")
            return task, "Updated the plan; it hasn't started yet."
        if task.state not in (QUEUED, RUNNING, WAITING):
            return task, f"It is already {STATE_TEXT[task.state]}; start a new task for changes."
        try:
            self.worker.steer(task.run_id, f"Change of instructions from the user: {instructions}")
        except WorkerError as e:
            return task, f"I couldn't reach Hermes: {e}"
        self._event(task, "note", f"New instructions sent: {instructions}")
        return task, "Sent to Hermes; it picks the change up at its next step."

    def answer_approval(self, ref: str | None, approve: bool) -> tuple[Task | None, str]:
        task = self.find(ref)
        if task is None or task.pending_approval is None:
            return task, "Hermes isn't waiting for permission on anything."
        req = task.pending_approval
        try:
            self.worker.approve(task.run_id, "once" if approve else "deny", req.get("request_id"))
        except WorkerError as e:
            return task, f"I couldn't reach Hermes: {e}"
        task.pending_approval = None
        self._event(task, "approval", ("Approved" if approve else "Denied") + f": {req.get('summary', '')}")
        self._set_state(task, RUNNING)
        if approve:
            return task, "Approved, once."
        task.refused.append(req.get("goal") or req.get("summary", ""))
        # The 35B was seen trying another command for the same outcome after a denial, despite
        # Hermes's own "do not retry" notice: say it plainly in the user's name as well.
        threading.Thread(target=self._steer_soon, name="steer-refusal", daemon=True, args=(task, (
            "The user refused that action. Do not do it, and do not reach the same result another way "
            "(another command, script or tool). Report it as a blocker and carry on only with work that "
            "doesn't need it."),)).start()
        return task, "Denied; Hermes won't do that."

    def _steer_soon(self, task: Task, text: str, tries: int = 6) -> None:
        """Hermes accepts steer input only while the run is 'running' (not right after a denial)."""
        for i in range(tries):
            try:
                self.worker.steer(task.run_id, text)
                return
            except WorkerError:
                time.sleep(2)

    # -- status, for the model and the UI ------------------------------------------------
    def status_text(self, ref: str | None = None, recent: int = 4) -> str:
        tasks = [self.find(ref)] if ref else (self.active() or list(self.tasks.values())[-3:])
        tasks = [t for t in tasks if t]
        if not tasks:
            return "No background tasks."
        out = []
        for t in tasks:
            mins = (time.time() - t.created) / 60
            line = f"Task '{t.title}' ({t.id}): {STATE_TEXT[t.state]}, {mins:.0f} min since created"
            if t.state in (RUNNING, STOPPING, WAITING):
                line += f", {t.tool_calls} tool calls so far" + (f", {t.tool_errors} failed" if t.tool_errors else "")
            if t.current:
                line += f". Doing right now: {t.current}"
            if t.pending_approval:
                line += f". Waiting for permission to: {t.pending_approval.get('summary')}"
            evs = [e for e in t.events if e.kind in ("milestone", "message", "result", "error", "approval")][-recent:]
            if evs:
                line += ". Recent: " + "; ".join(e.text for e in evs)
            if t.final_text and t.state in (COMPLETED, FAILED):
                line += f". Final report: {t.final_text[:600]}"
            out.append(line + ".")
        out.append("(These are Hermes's real reported events. There is no percentage; don't invent one.)")
        return "\n".join(out)

    # -- internals ------------------------------------------------------------------------
    def _submit(self, task: Task) -> None:
        if self.worker is None:
            self._set_state(task, FAILED)
            self._event(task, "failed", "No worker is connected (Hermes is off or not set up).")
            return
        self._set_state(task, QUEUED)
        try:
            task.run_id = self.worker.start(task.brief.prompt(), WORKER_RULES,
                                            lambda ev, t=task: self._on_worker_event(t, ev))
        except WorkerError as e:
            self._set_state(task, FAILED)
            self._event(task, "failed", f"Couldn't start: {e}")
            self.announce(task, f"Hermes couldn't start '{task.title}': {e}", "high")
            return
        if self.store is not None:
            self.store.upsert_task(task.id, task.title, task.state, task.request, task.run_id)
        self._event(task, "started", "Sent to Hermes.")

    def reattach(self, rows: list[dict]) -> list[str]:
        """After an app restart: follow tasks still running on the worker. Returns the ids re-attached."""
        done = []
        for r in rows:
            if self.worker is None:
                break
            try:
                info = self.worker.status(r["run_id"])
            except WorkerError:
                continue                       # worker unreachable, or Hermes forgot the run
            task = Task(id=r["id"], request=r.get("detail") or r["title"],
                        brief=Brief(title=r["title"], objective=r.get("detail") or r["title"]), major=False,
                        state=RUNNING, created=r["created_at"], run_id=r["run_id"])
            with self._lock:
                self.tasks[task.id] = task
            self._event(task, "note", f"App restarted; following the task again (Hermes says: {info.get('status')}).")
            self.worker.follow(task.run_id, lambda ev, t=task: self._on_worker_event(t, ev))
            done.append(task.id)
        return done

    def _on_worker_event(self, task: Task, ev: dict) -> None:
        name = ev.get("event", "")
        if name in ("run.queued",):
            self._set_state(task, QUEUED)
        elif name == "message.delta":
            if task.state == QUEUED:
                self._set_state(task, RUNNING)
            task._line += ev.get("delta", "")
            changed = False
            while "\n" in task._line:
                line, task._line = task._line.split("\n", 1)
                changed |= self._on_line(task, line)
            if not changed:
                return                    # plain text: too fine-grained for the timeline
        elif name == "message.interim":
            text = (ev.get("text") or ev.get("message") or "").strip()
            if text and not (_NOTE.search(text) or _ANSWER.search(text) or re.search(r"\b(NOTE|ANSWER q?\d+)\s*:", text)):
                self._event(task, "milestone", text[:300])
                self.announce(task, text[:300], "normal")
        elif name == "tool.started":
            if task.state == WAITING:      # Hermes moved on: the approval was answered or timed out
                task.pending_approval = None
            if task.state in (QUEUED, WAITING):
                self._set_state(task, RUNNING)
            if task._line:
                self._on_line(task, task._line)
                task._line = ""
            said = "".join(task._text).strip()
            task._text.clear()             # text before a tool call is narration, not the final report
            if said:
                self._event(task, "narration", said.replace("\n", " ")[:300])
            task.current = f"{ev.get('tool')}: {(ev.get('preview') or '')[:120]}".rstrip(": ")
            self._event(task, "operation", task.current)
        elif name == "tool.completed":
            task.tool_calls += 1
            err = bool(ev.get("error"))
            task.tool_errors += err
            prev = (ev.get("preview") or "").strip().replace("\n", " ")[:200]
            self._event(task, "error" if err else "result",
                        f"{ev.get('tool')} {'failed' if err else 'done'} in {ev.get('duration', 0):.1f}s"
                        + (f": {prev}" if prev else ""))
            task.current = ""
        elif name in ("subagent.start", "subagent.complete"):
            self._event(task, "milestone", f"{'Started' if name.endswith('start') else 'Finished'} a sub-agent"
                        + (f": {ev.get('preview')}" if ev.get("preview") else ""))
        elif name == "approval.request":
            summary = ev.get("description") or ev.get("command") or "an action that needs permission"
            again = f" It's asking again after you refused: {task.refused[-1]}." if task.refused else ""
            task.pending_approval = {"request_id": ev.get("request_id"), "summary": str(summary)[:300] + again,
                                     "choices": ev.get("choices", []), "goal": str(summary)[:300]}
            self._set_state(task, WAITING)
            self._event(task, "approval", f"Asks permission: {summary}.{again}")
            self.announce(task, f"Hermes wants permission on '{task.title}': {summary}.{again}", "high")
        elif name == "approval.responded":
            task.pending_approval = None
            if task.state == WAITING:
                self._set_state(task, RUNNING)
        elif name == "connection.lost":
            self._event(task, "error", f"Lost connection to Hermes, retrying: {ev.get('error', '')[:150]}")
        elif name in TERMINAL_EVENTS:
            if task._line:
                self._on_line(task, task._line)
                task._line = ""
            task.final_text = (ev.get("output") or "".join(task._text).strip() or ev.get("text") or "")[:4000]
            task.current = ""
            task.pending_approval = None
            if name == "run.completed":
                state, kind = COMPLETED, "completed"
            elif name in ("run.cancelled", "run.interrupted"):
                state, kind = CANCELLED, "cancelled"
            else:
                state, kind = FAILED, "failed"
            self._set_state(task, state)
            reason = ev.get("error") or ev.get("turn_exit_reason") or ""
            if state == FAILED and re.search(r"connection error|connect(ion)? refused|11434", str(reason), re.I):
                # seen live: Ollama on the worker laptop wasn't running, so Hermes had no model
                reason = (f"{reason} Hermes couldn't reach its model: check that Ollama is running on the "
                          "worker laptop.").strip()
            self._event(task, kind, {COMPLETED: "Finished.", CANCELLED: "Stopped.",
                                     FAILED: f"Failed{': ' + str(reason) if reason else '.'}"}[state])
            summary = task.final_text[:500] if task.final_text else ""
            text = {COMPLETED: f"Hermes finished '{task.title}'. Its report: {summary}",
                    CANCELLED: f"Hermes stopped '{task.title}' as asked.",
                    FAILED: f"Hermes couldn't finish '{task.title}'. {reason} {summary}".strip()}[state]
            self.announce(task, text, "high")
        if task.state in (QUEUED, RUNNING, WAITING) and any(not q.sent for q in task.mailbox):
            self._send_mailbox(task)
        self.on_update(task)

    # -- step notes and mailbox (Phase 7) ---------------------------------------------------
    def _on_line(self, task: Task, line: str) -> bool:
        """One complete line of Hermes's text. Returns True if it was a note or an answer."""
        m = _ANSWER.match(line.strip())
        if m:
            qid, answer = int(m.group(1)), m.group(2).strip()
            q = next((q for q in task.mailbox if q.id == qid), None)
            if q is not None and q.answer is None:
                q.answer, q.answered = answer[:400], time.time()
                self._event(task, "answer", f"Answer to q{qid}: {q.answer}")
                self.announce(task, f'Hermes answered the user\'s question "{q.text}": {q.answer}', "high")
            return True
        m = _NOTE.match(line.strip())
        if m:
            note = m.group(1).strip()[:300]
            if task.notes and task.notes[-1][1] == note:
                return True
            task.notes.append((time.time(), note))
            del task.notes[:-30]
            self._event(task, "note", note)
            return True
        if line.strip():
            task._text.append(line + "\n")
        return False

    def ask(self, ref: str | None, question: str) -> tuple[Task | None, str]:
        """Queue a user question for Hermes. Hermes reads it between steps, never mid-step."""
        task = self.find(ref)
        if task is not None and task.state == PROPOSED:
            return task, (f"'{task.title}' hasn't started: it's waiting for the user's go-ahead, so Hermes hasn't "
                          "seen it and can't be asked yet.")
        if task is None or task.state not in (QUEUED, RUNNING, WAITING):
            return task, "No task is running right now, so there's nobody to ask."
        q = Question(id=len(task.mailbox) + 1, text=question.strip()[:400])
        task.mailbox.append(q)
        self._event(task, "question", f"Asked Hermes q{q.id}: {q.text}")
        self._send_mailbox(task)           # Hermes holds it until its current step ends
        self.on_update(task)
        waiting = sum(1 for x in task.mailbox if x.answer is None) - 1
        return task, (f"Question q{q.id} is in Hermes's mailbox"
                      + (f" behind {waiting} other question(s)" if waiting > 0 else "")
                      + ". Hermes reads it when its current step ends, then answers.")

    def _send_mailbox(self, task: Task) -> None:
        if self.worker is None or not task.run_id:
            return
        for q in task.mailbox:
            if q.sent:
                continue
            try:
                self.worker.steer(task.run_id, f"MAILBOX q{q.id}: {q.text}\n(A question from the user. Answer it "
                                  f"first, in one or two sentences, on one line starting 'ANSWER q{q.id}:', "
                                  "then carry on with the task.)")
                q.sent = True
            except WorkerError:
                return                     # e.g. not accepting steer right now: retried on the next event

    def briefing(self, task: Task | None = None, notes: int = 4) -> str:
        """What the chat model may say about the running task: only real notes and answers."""
        tasks = [task] if task else self.active()
        if not tasks:
            return ""
        out = []
        for t in tasks:
            mins = (time.time() - t.created) / 60
            if t.state == PROPOSED:
                # seen live: a drafted plan with no notes was called "warming up", and the chat model
                # then said Hermes was warming up and that it was asking it things
                out.append(f"Task '{t.title}': plan drafted {mins:.0f} min ago but NOT started. It is waiting for "
                           "the user to say yes. Hermes hasn't seen it, so there is nothing from Hermes and nobody "
                           "to ask yet. If asked about it, say exactly that and ask whether to start it.")
                continue
            lines = [f"Task '{t.title}': {STATE_TEXT[t.state]}, started {mins:.0f} min ago."]
            if t.notes:
                lines.append("Hermes's latest step notes (oldest first):")
                lines += [f"  [{time.strftime('%H:%M:%S', time.localtime(ts))}] {n}" for ts, n in t.notes[-notes:]]
            else:
                lines.append("No step notes yet: Hermes is still warming up (reading its instructions). If asked, "
                             "say it's still warming up and there's nothing to report yet.")
            if t.current:
                lines.append(f"Doing right now: {t.current}")
            if t.pending_approval:
                lines.append(f"Waiting for the user's permission: {t.pending_approval.get('summary')}")
            for q in t.mailbox[-3:]:
                lines.append(f"  Mailbox q{q.id} \"{q.text}\": "
                             + (f"Hermes answered: {q.answer}" if q.answer else "not answered yet (Hermes answers between steps)."))
            out.append("\n".join(lines))
        return ("Live from Hermes (real; the only facts you have about the task):\n" + "\n".join(out) +
                "\nOnly mention this if the user asks about the task. Any detail not written above (a file name, "
                "a number, a result, what it will do next) is unknown to you: say \"I don't know yet\" and call "
                "ask_hermes. Never fill the gap with a guess.")

    def idle_note(self, recent_s: float = 1800) -> str:
        """No task running: say so, so the chat model can't claim Hermes is busy (seen live: it told the
        user "Hermes is now running that test" when nothing had started)."""
        line = ("Hermes status (real): Hermes is NOT working on anything right now. No task is running. Never "
                "say Hermes is running, doing or checking something. To start work, call delegate_task. Only mention Hermes if the user asks about it.")
        with self._lock:
            done = [t for t in self.tasks.values() if time.time() - t.updated < recent_s]
        if done:
            t = max(done, key=lambda x: x.updated)
            why = t.final_text[:200] if t.state == COMPLETED else (t.events[-1].text[:200] if t.events else "")
            line += f" The last task, '{t.title}', {STATE_TEXT[t.state]}" + (f": {why}" if why else ".")
        return line

    def _set_state(self, task: Task, state: str) -> None:
        task.state = state
        task.updated = time.time()
        if self.store is not None:
            self.store.upsert_task(task.id, task.title, state, task.request, task.run_id)
        self.on_update(task)

    def _event(self, task: Task, kind: str, text: str) -> None:
        task.events.append(TaskEvent(time.time(), kind, text))
        task.updated = time.time()
        if self.store is not None:
            self.store.add_task_event(task.id, kind, text)
        self.on_update(task)
