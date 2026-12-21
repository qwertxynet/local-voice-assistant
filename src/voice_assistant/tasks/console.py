"""Run-specific phone snapshots and commands. Never use fuzzy title lookup here."""
from ..fasttools import redact


def console_snapshot(c, tid):
    t = c.tasks.get(tid)
    if t is None:
        return {"type": "task_detail", "task": tid, "missing": True}
    events = [{"t": e.ts, "kind": e.kind, "text": redact(e.text)[:1500],
               "source": e.source} for e in t.events[-120:]]
    events.extend({"t": ts, "kind": "log", "text": text, "source": t.computer}
                  for ts, text in list(t.run_logs))
    events.sort(key=lambda item: item["t"])
    direct = c.direct and c.direct.task is t
    mode = ""
    if t.state == "proposed":
        mode = "plan"
    elif t.state in ("running", "queued", "waiting_approval"):
        if t.run_id:
            mode = "steer"
        elif direct and c.direct.accepting:
            mode = "next"
        elif t.source == "IRC" and t.model.startswith("Qwen-"):
            mode = "irc"
    return {"type": "task_detail", "task": tid, "state": t.state, "label": t.label,
            "title": t.title, "events": events, "mode": mode,
            "partial": redact(t.partial[-6000:]) if t.live else "",
            "result": redact(t.final_text)[:4000], "current": redact(t.current),
            "approval": (t.pending_approval or {}).get("summary"),
            "can_stop": t.live and t.state != "stopping" and t.source != "Quick tool"}


def command(c, tid, action, text):
    t = c.tasks.get(tid)
    if t is None:
        return "Task unavailable. Reopen Tasks."
    if not t.live:
        return "This task has ended."
    if action == "stop":
        return c.stop(t.id)[1]
    if action not in ("ask", "change") or not isinstance(text, str) or not text.strip():
        return "Enter a message."
    text = text.strip()
    if len(text) > 400:
        return "Use up to 400 characters."
    if t.source == "IRC":
        return c.crew_command(t, action, text)
    if not t.run_id and c.direct and c.direct.task is t:
        return c.direct.queue_update(t, action, text)
    if not t.run_id and t.state != "proposed":
        return "Waiting for the worker. Send again when it starts."
    if action == "ask":
        return c.ask(t.id, text)[1]
    return c.change(t.id, text)[1]
