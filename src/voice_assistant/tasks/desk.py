"""Runs the conversational model's tool calls against the coordinator.

Results are short factual texts the model turns into speech. Safety rule:
approving a plan or a Hermes permission request by voice only counts when the
user's own words say yes (the model's word alone is not enough).
"""
from __future__ import annotations

import re

from .coordinator import STATE_TEXT, TaskCoordinator

_YES = re.compile(r"\b(yes|yeah|yep|yup|sure|ok(ay)?|go( ahead| for it)?|do it|approved?|sounds good|"
                  r"fine|let'?s do it|start( it)?|green light|please do)\b", re.I)
_NO = re.compile(r"\b(no|nope|don'?t|do not|deny|denied|stop|cancel|wait|hold on|never)\b", re.I)


def says_yes(text: str) -> bool:
    return bool(_YES.search(text)) and not _NO.search(text)


def says_no(text: str) -> bool:
    return bool(_NO.search(text))


def live_status(coordinator: TaskCoordinator, user_text: str) -> str:
    """While a task runs, every user message carries the real briefing (latest step notes, mailbox),
    so the chat model answers from facts and knows when there's nothing to report yet."""
    return coordinator.briefing() if coordinator.active() else coordinator.idle_note()


_BUSY_CLAIM = re.compile(r"\b(Hermes|he|it)(\s+is|'s)\s+(now\s+)?(running|working on|doing|handling|on it|checking|"
                         r"testing|setting up|busy)\b|\b(I'?ve|I have|I just)\s+(started|handed|sent|passed|given|kicked off)\b",
                         re.I)
_ASKING = re.compile(r"\b(I'?m|I am|I'?ll|I will|let me) (go |be )?ask(ing)?\b|\basking (the big model|hermes)\b", re.I)


class ToolDesk:
    def __init__(self, coordinator: TaskCoordinator, context_fn=lambda: ""):
        self.c = coordinator
        self.context_fn = context_fn          # recent conversation, for the brief

    def __call__(self, name: str, args: dict, user_text: str) -> str:
        fn = getattr(self, f"_{name}", None)
        if fn is None:
            return f"Unknown tool {name}."
        return fn(args, user_text)

    def kept_promise(self, said: str, user_text: str) -> str | None:
        """The reply claimed an action but called no tool. If it promised to ask the big model while a
        task runs, file the question so the promise is true. Otherwise the user just heard something
        false, so it's corrected out loud."""
        if not user_text.strip():
            return None
        active = self.c.active()
        if _ASKING.search(said):
            if active:
                task, msg = self.c.ask(None, user_text)
                if task is not None and task.mailbox and "mailbox" in msg:
                    return msg
            else:
                task, msg = None, "No task is running, so there was nobody to ask."
            why = msg.replace("the user's", "your").replace("the user", "you")
            self.c.announce(task, f"Correction: I didn't actually ask Hermes. {why}", "high")
            return None
        if _BUSY_CLAIM.search(said) and not [t for t in active if t.state != "proposed"]:
            self.c.announce(None, "Correction: Hermes isn't working on anything right now. Nothing was started. "
                                  "Tell me what you'd like it to do and I'll hand it over.", "high")
        return None

    def _delegate_task(self, a: dict, user_text: str) -> str:
        request = (a.get("request") or a.get("objective") or user_text).strip()
        if not request:
            return "No request given; ask the user what they want done."
        task = self.c.delegate(request, bool(a.get("major")), self.context_fn())
        b = task.brief
        if task.state == "proposed":
            return (f"Plan drafted for '{b.title}' but NOT started: it needs the user's approval. "
                    f"Plan: {b.plan_summary or b.objective} Deliverables: {', '.join(b.deliverables) or 'as described'}. "
                    "Summarize the plan in a sentence or two and ask if they want Hermes to go ahead.")
        if task.state == "failed":
            last = task.events[-1].text if task.events else "unknown error"
            return f"Could not start '{b.title}': {last}"
        return (f"Started '{b.title}' with Hermes. It works in the background on the other laptop and "
                "this can take a while; you'll get updates. Tell the user briefly.")

    def _task_status(self, a: dict, user_text: str) -> str:
        return self.c.status_text(a.get("task"))

    def _stop_task(self, a: dict, user_text: str) -> str:
        task, msg = self.c.stop(a.get("task"))
        return msg if task is None else f"'{task.title}': {msg}"

    def _change_task(self, a: dict, user_text: str) -> str:
        instructions = (a.get("instructions") or user_text).strip()
        task, msg = self.c.change(a.get("task"), instructions)
        return msg if task is None else f"'{task.title}': {msg}"

    def _approve_plan(self, a: dict, user_text: str) -> str:
        task = self.c.find(a.get("task"))
        if task is None or task.state != "proposed":
            state = STATE_TEXT.get(task.state, "") if task else ""
            return f"There's no plan waiting for approval{' (that task is ' + state + ')' if task else ''}."
        if not says_yes(user_text):
            return ("Not started: the user's words weren't a clear yes. Ask them directly whether "
                    f"Hermes should start '{task.title}'.")
        self.c.approve_plan(task.id)
        return f"Approved by the user. '{task.title}' is now {STATE_TEXT[task.state]} with Hermes."

    def _ask_hermes(self, a: dict, user_text: str) -> str:
        question = (a.get("question") or user_text).strip()
        task, msg = self.c.ask(a.get("task"), question)
        if task is None or "mailbox" not in msg:
            return msg + " Say so plainly."
        return msg + " Tell the user: \"Good question, I'm asking the big model.\" Don't guess the answer."

    def _answer_approval(self, a: dict, user_text: str) -> str:
        approve = bool(a.get("approve"))
        if approve and not says_yes(user_text):
            return "Not approved: the user's words weren't a clear yes. Ask them plainly: yes or no?"
        if not approve and not says_no(user_text) and says_yes(user_text):
            return "The user seems to have said yes; check again before denying."
        task, msg = self.c.answer_approval(a.get("task"), approve)
        return msg if task is None else f"'{task.title}': {msg}"
