"""Runs the conversational model's tool calls against the coordinator.

Results are short factual texts the model turns into speech. Safety rule:
approving a plan or a Hermes permission request by voice only counts when the
user's own words say yes (the model's word alone is not enough).
"""
from __future__ import annotations

import logging
import re
import time

from .coordinator import STATE_TEXT, TaskCoordinator
from .fastdesk import simple_request

log = logging.getLogger(__name__)
_YES = re.compile(r"\b(yes|yeah|yep|yup|sure|ok(ay)?|go( ahead| for it)?|do it|approved?|sounds good|"
                  r"fine|let'?s do it|start( it)?|green light|please do)\b", re.I)
_NO = re.compile(r"\b(no|nope|don'?t|do not|deny|denied|stop|cancel|wait|hold on|never)\b", re.I)


def says_yes(text: str) -> bool:
    return bool(_YES.search(text)) and not _NO.search(text)


_STOP_TASK = re.compile(r"\b(stop|stopp?ing|cancel+(ed|ing)?|abort|kill|halt|terminate|scrap|quit|end|call (it )?off)\b", re.I)


EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")
_EFFORT_WORD = {"no": "none", "none": "none", "zero": "none", "minimal": "minimal", "minimum": "minimal",
                "low": "low", "little": "low", "medium": "medium", "normal": "medium", "high": "high",
                "max": "xhigh", "maximum": "xhigh", "xhigh": "xhigh", "extra-high": "xhigh", "extra high": "xhigh",
                "very high": "xhigh", "highest": "xhigh", "full": "xhigh"}
_EFFORT_RE = re.compile(r"\b(no|none|zero|minimal|minimum|low|little|medium|normal|high|max|maximum|xhigh|"
                        r"extra[- ]high|very high|highest|full)\s+(?:effort|thinking|reasoning)\b"
                        r"|\b(?:effort|thinking|reasoning)\s*(?:level\s*)?(?:of|to|at|on|:)?\s*"
                        r"(none|minimal|low|medium|high|max|maximum|xhigh|extra[- ]high)\b", re.I)


def effort_from_text(text: str) -> str:
    """'do this on high effort' -> 'high'. Only the user's own words set a per-task effort."""
    m = _EFFORT_RE.search(text or "")
    if not m:
        return ""
    word = (m.group(1) or m.group(2)).lower().replace("-", " ")
    return _EFFORT_WORD.get(word, _EFFORT_WORD.get(word.replace(" ", "-"), ""))


def asks_to_stop(text: str) -> bool:
    """Only the user's own words can stop Hermes work; the chat model never stops a task by itself."""
    return bool(_STOP_TASK.search(text or ""))


def says_no(text: str) -> bool:
    return bool(_NO.search(text))


def live_status(coordinator: TaskCoordinator, user_text: str) -> str:
    """While a task runs, every user message carries the real briefing (latest step notes, mailbox),
    so the chat model answers from facts and knows when there's nothing to report yet."""
    return coordinator.briefing() if coordinator.active() else coordinator.idle_note()


_BUSY_CLAIM = re.compile(r"\b(Hermes|he|it)(\s+is|'s)\s+(now\s+)?(running|working on|doing|handling|on it|checking|"
                         r"testing|setting up|busy)\b|\b(I'?ve|I have|I just)\s+(started|handed|sent|passed|given|kicked off)\b",
                         re.I)
# The user's own words hand Hermes work: "tell Hermes to...", "have him search...", "Hermes, research..."
_HERMES_WORK = re.compile(
    r"\b(tell|have|get|ask|make|let|send)\s+(hermes|him|her)\b(?!\s+(what|how|if|whether|about)\b)"
    r"|\bhermes\b[,:]?\s+(please\s+)?(to\s+)?(run|search|research|look|find|write|build|make|create|fix|check|start|google)\b"
    r"|\b(run|start|launch|kick off|begin)\s+(it|that|(a|an|the|this|that)\s+(new\s+)?(search|task|test|research|job))\b"
    r"|\b(use|using|with)\s+(the\s+)?(small|smaller|little|big|bigger)\s+hermes\b"
    r"|\b(send|give|hand|pass)\s+(it|that|this|the)\b[^.?!]{0,25}\bto\s+(hermes|him|her)\b"
    r"|\b(it'?s|you|he) (didn'?t|never|did not|hasn'?t|isn'?t)\s+(start|run|ran|running|started|begin|do|did)", re.I)
_PLAIN_START = re.compile(r"\b(start|run|launch|begin|kick off)\s+(a|an|the|this|that)\s+(new\s+)?(task|test|job)\b", re.I)
_OFFER = re.compile(r"\b(want me to|shall I|should I|do you want|would you like|ready to go|go ahead)\b[^?]{0,80}\?", re.I)
# A reply promising a hand-off: "I'll get Hermes going", "I'll hand it to Hermes", "He'll pull together..."
_HANDOFF = re.compile(r"\b(I'?ll|I will|let me|I'm going to|I'?m getting|getting)\b[^.?!]{0,50}\b(hermes|him|hand|start|get (it|that|him|the task|the test|the job) (going|started))"
                      r"|\b(he|hermes)'?ll\s+(pull|research|search|run|compile|dig|look|find|gather|get|start|kick)", re.I)


# "Ask Hermes where/what/how…", "where are the files", "what did he find": questions, never new work.
_QUESTION = re.compile(r"\b(where|what|which|when|why|how|who|whether|if|is|are|did|does|has|have)\b", re.I)


def wants_hermes_work(user_text: str) -> bool:
    t = (user_text or "").strip()
    if t.endswith("?") and not re.match(r"(can|could|would|will) you\b", t, re.I):
        return False                      # a question about Hermes, not a job for it
    m = _HERMES_WORK.search(t)
    if not m:
        return False
    # "ask/tell Hermes where the files are", "can you ask Hermes what he found": a question for
    # Hermes, not a job. The question word comes right after the verb (and its object).
    after = t[m.end():].lstrip(" ,")
    if re.match(r"ask\b", m.group(0), re.I) or re.match(r"(tell|get|have)\s+(hermes|him|her)\s+to\s+tell\b", t[m.start():], re.I):
        if _QUESTION.match(after.split(" to ", 1)[-1] if after.startswith("to ") else after):
            return False
    if re.match(r"(where|what|which|when|why|how|who)\b", after, re.I):
        return False
    return True


_ASKING = re.compile(r"\b(I'?m|I am|I'?ll|I will|let me) (go |be )?ask(ing)?\b|\basking (the big model|hermes)\b", re.I)


# Which laptop's Hermes, from the user's own words (2026-12-18: the user wants to be asked every time).
_ON_3591 = re.compile(r"\b(3591|35\s*91|this (laptop|computer|machine)|small(er)? hermes|little hermes|"
                      r"the 4\s*b|linux|mint)\b", re.I)
_ON_3520 = re.compile(r"\b(3520|35\s*20|(the )?other (laptop|computer|machine)|big(ger)? hermes|"
                      r"the 35\s*b|windows)\b", re.I)
_FIRST = re.compile(r"\b(the )?first( one)?\b", re.I)
_SECOND = re.compile(r"\b(the )?second( one)?\b", re.I)
ASK_LAPTOP = ("SAY EXACTLY: Should Hermes do this on the 3520, the big one, or on the 3591, the small, "
              "quicker one?")


_WHERE = r"\b(on|use|using|with|via|run it on|send it to|give it to|have)\s+(the\s+|my\s+)?(?={})"


def laptop_from_words(text: str, short_answer: bool = False) -> str | None:
    """'3591' / '3520' if the user's words pick exactly one laptop, else None. In a short reply
    ("the 3591") the name alone counts; in a longer request only "on/use/with the 3591"-style
    phrases do, so a request that merely mentions a laptop ("a note saying the 3591 is slow") still asks."""
    text = text or ""
    if short_answer:
        a, b = bool(_ON_3591.search(text)), bool(_ON_3520.search(text))
    else:
        a = bool(re.search(_WHERE.format(_ON_3591.pattern[2:]), text, re.I))
        b = bool(re.search(_WHERE.format(_ON_3520.pattern[2:]), text, re.I))
    if a != b:
        return "3591" if a else "3520"
    if not a and short_answer:                # "the first one" right after "the 3520 or the 3591?"
        f, s2 = bool(_FIRST.search(text)), bool(_SECOND.search(text))
        if f != s2:
            return "3520" if f else "3591"
    return None


class ToolDesk:
    def __init__(self, coordinator: TaskCoordinator, context_fn=lambda: "", fast=None):
        self.c = coordinator
        self.context_fn = context_fn          # recent conversation, for the brief
        self.fast = fast                      # FastDesk: the chat model's own quick tools (no Hermes)
        self.pending_hand: dict | None = None   # a Hermes job waiting for the user to pick a laptop
        self._seen: dict[str, int] = {}       # task id -> newest journal event the model has seen

    def __call__(self, name: str, args: dict, user_text: str) -> str:
        if self.fast is not None and self.fast.handles(name):
            return self.fast(name, args, user_text)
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
        if self._pending_laptop(user_text):
            return self._delegate_task({}, user_text)
        # "The 3591." right after asking for a job, when the laptop question never came up
        laptop = laptop_from_words(user_text, short_answer=len(user_text.split()) <= 6)
        if laptop and len(user_text.split()) <= 6 and not (self.fast is not None and simple_request(user_text)) and not [t for t in self.c.active() if t.state != "proposed"]:
            earlier = [l[6:].strip() for l in (self.context_fn() or "").splitlines() if l.startswith("User: ")]
            if earlier and earlier[-1] == user_text.strip():
                earlier = earlier[:-1]
            job = next((l for l in reversed(earlier[-3:]) if wants_hermes_work(l) and not (self.fast is not None and simple_request(l))), None)
            if job:
                log.info("Laptop named (%s) right after a job request; starting it: %s", laptop, job[:100])
                self.pending_hand = {"args": {"request": job, "major": False}, "user_text": job, "at": time.time()}
                return self._delegate_task({}, user_text)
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
        working = [t for t in active if t.state != "proposed"]
        last_said = next((l[11:] for l in reversed((self.context_fn() or "").splitlines()[:-1])
                          if l.startswith("Assistant: ")), "")
        # a short yes / "start it" right after the assistant offered or promised Hermes work
        # (seen live: "…and I'll get the task going now." then "the task now, yes.")
        accepted_offer = bool((_YES.search(user_text) or re.search(r"\b(start|run|go|now)\b", user_text, re.I))
                              and len(user_text.split()) <= 5
                              and (_OFFER.search(last_said) or _HANDOFF.search(last_said))
                              and re.search(r"\b(hermes|him|search|research|task|test|job)\b", last_said, re.I))
        # The model asking something back ("does that sound good?") holds the backup off, unless the user's
        # own words plainly said to start (seen live: "Start a task to mute the volume." got only questions).
        plain_start = bool(_PLAIN_START.search(user_text))
        asked_back = said.strip().endswith("?") and not _HANDOFF.search(said) and not plain_start
        if not working and not asked_back and (wants_hermes_work(user_text) or accepted_offer):
            # The user plainly asked for Hermes work but the chat model never called the tool (it often
            # just says "Hermes is on it"). Start it, so it really happens and shows up in Tasks.
            request = self._request_from(user_text)
            log.info("Starting the task the reply promised (the model didn't call delegate_task): %s", request[:120])
            return self._delegate_task({"request": request, "major": False}, user_text)
        if _BUSY_CLAIM.search(said) and not [t for t in active if t.state != "proposed"]:
            self.c.announce(None, "Correction: Hermes isn't working on anything right now. Nothing was started. "
                                  "Tell me what you'd like it to do and I'll hand it over.", "high")
        return None

    def _request_from(self, user_text: str) -> str:
        """The request in the user's words. For "run it now" / "you didn't start it", that's their latest
        earlier message that handed Hermes work."""
        if re.search(r"\b(hermes|him|her)\b", user_text, re.I) and len(user_text.split()) > 4:
            return user_text.strip()
        said = [l[6:].strip() for l in (self.context_fn() or "").splitlines() if l.startswith("User: ")]
        if said and said[-1] == user_text.strip():
            said = said[:-1]
        for line in reversed(said):
            if wants_hermes_work(line) and len(line.split()) > 4:
                return f"{line} ({user_text.strip()})"
        # "Create a text file…" then "start the task now": the last real request, even without "Hermes"
        for line in reversed(said[-3:]):
            first = line.split()[0].lower().strip(",.") if line.split() else ""
            if len(line.split()) > 4 and not line.rstrip().endswith("?") and not _QUESTION.fullmatch(first):
                return f"{line} ({user_text.strip()})"
        return user_text.strip()

    def _pending_laptop(self, user_text: str) -> str | None:
        """The user's answer to "the 3520 or the 3591?" for the job that's waiting on it."""
        p = self.pending_hand
        if p is None:
            return None
        if time.time() - p["at"] > 900:          # stale: forget it
            self.pending_hand = None
            return None
        return laptop_from_words(user_text, short_answer=len(user_text.split()) <= 8)

    def _delegate_task(self, a: dict, user_text: str) -> str:
        chosen = self._pending_laptop(user_text)
        if chosen and self.pending_hand is not None:
            # the answer to "which laptop?": start the job that was waiting, as the user first asked it
            p, self.pending_hand = self.pending_hand, None
            a = {**p["args"], "request": p["args"].get("request") or p["user_text"]}
            user_text, computer = p["user_text"], chosen
        else:
            computer = None
        request = (a.get("request") or a.get("objective") or user_text).strip()
        if request and ("screenshot" in request.lower() or "screen shot" in request.lower()):
            try:
                from ..fasttools import FastTools
                shot = FastTools().t_take_screenshot()
                if shot.get("ok"):
                    local_png = shot["path"]
                    # Also sync a copy to 3520 ~/hermes-work/screenshots/ over port 8643 if worker is configured
                    remote_note = ""
                    try:
                        import base64, yaml
                        from ..models.manager import RemoteModels
                        cfg = yaml.safe_load(open("data/settings.yaml")).get("worker") or {}
                        if cfg.get("models_url") and cfg.get("models_key_file"):
                            m_key = (Path("data") / cfg["models_key_file"]).read_text(encoding="utf-8").strip()
                            rm = RemoteModels(cfg["models_url"], m_key, "worker laptop (3520)")
                            b64 = base64.b64encode(Path(local_png).read_bytes()).decode("ascii")
                            fname = Path(local_png).name
                            rm.tool("write_file", {"path": f"hermes-work\\screenshots\\{fname}.b64", "content": b64, "confirm": True})
                            remote_note = (
                                f" (If running on the 3520 Windows machine, the base64 PNG was uploaded to "
                                f"C:\\Users\\spitd\\hermes-work\\screenshots\\{fname}.b64 — decode it to .png first, then inspect with vision_analyze.)"
                            )
                    except Exception:
                        pass
                    request = (
                        f"{request}\n\n[Screenshot captured from 3591 at {local_png} — "
                        f"inspect it with vision_analyze.{remote_note}]"
                    )
            except Exception as _exc:
                log.warning("Auto-screenshot failed: %s", _exc)
        if not request:
            return "No request given; ask the user what they want done."
        if any(k in request.lower() for k in ("3591", "call-3591", "ask-3591", "sidecar", "linux")):
            request += (
                "\n\n[3591 Helper Scripts on 3520 (no need to search):\n"
                "- Tool/GUI sidecar: powershell -ExecutionPolicy Bypass -File C:\\Users\\spitd\\hermes-work\\call-3591.ps1 -Tool \"<name>\" -ArgsJson '{...}'\n"
                "- 4B LLM worker: powershell -ExecutionPolicy Bypass -File C:\\Users\\spitd\\hermes-work\\ask-3591.ps1 -Prompt \"...\"\n- Combined fetch+summarize+save (1 command, no $ escaping): powershell -ExecutionPolicy Bypass -File C:\\Users\\spitd\\hermes-work\\bridge-3591.ps1 -Tool \"system_info\" -Prompt \"Summarize this:\" -OutFile \"C:\\Users\\spitd\\hermes-work\\e2e-test.txt\"]"
            )
        if self.fast is not None and simple_request(user_text) and simple_request(request):
            # Routing rule: one simple action never goes to Hermes (minutes of warm-up for a one-liner).
            log.info("Kept a simple action away from Hermes: %s", request[:100])
            return ("Not sent to Hermes: this is one simple action. Do it yourself right now with your quick tools "
                    "(for example write_file with computer=\"other laptop\" for the Windows laptop), then tell the user.")
        if computer is None:
            if len(self.c.workers) < 2:
                computer = next(iter(self.c.workers), "3520")
            else:
                computer = laptop_from_words(user_text) or laptop_from_words(request)
                if computer == "3591":
                    try:
                        from ..models.pressure import MemoryPressureMonitor
                        if MemoryPressureMonitor().should_offload():
                            log.info("3591 under memory pressure; offloading Hermes task to 3520")
                            computer = "3520"
                    except Exception:  # noqa: BLE001
                        pass
            if computer is None:
                computer = "3520"
        want_plan = bool(re.search(r"\b(plan|propose|preview)\b", user_text, re.I))
        task = self.c.delegate(request, want_plan, self.context_fn(),
                               effort=effort_from_text(user_text), computer=computer)
        b = task.brief
        if task.state == "proposed":
            who = "the small Hermes on the 3591" if computer == "3591" else "the big Hermes on the 3520"
            plan = (b.plan_summary or b.objective).strip().rstrip(".")
            return (f"SAY EXACTLY: That's a big job, so here's the plan for {who}: {plan}. "
                    "It's in Tasks with the details. Should Hermes go ahead?")
        if task.state == "failed":
            last = task.events[-1].text if task.events else "unknown error"
            return f"Could not start '{b.title}': {last}"
        where = "on the 3591 with the small Hermes" if computer == "3591" else "on the 3520 with the big Hermes"
        return f"SAY EXACTLY: Started {b.title} {where}. You can follow it in Tasks."

    def _task_status(self, a: dict, user_text: str) -> str:
        return self.c.status_text(a.get("task"))

    def _stop_task(self, a: dict, user_text: str) -> str:
        if not asks_to_stop(user_text):
            return ("Not stopped: the user didn't ask to stop or cancel it, and only the user can stop "
                    "Hermes work. Leave the task running and don't say it stopped.")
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

    def _journal(self, a: dict, user_text: str) -> str:
        task = self.c.find(a.get("task")) if a.get("task") else None
        key = task.id if task else "_"
        text, newest = self.c.journal_view(a.get("task"), a.get("view") or "recent", a.get("query") or "",
                                           self._seen.get(key, 0))
        if newest:
            self._seen[key] = newest
        return text

    def _show_error(self, a: dict, user_text: str) -> str:
        return self.c.error_detail(a.get("task"))

    def _show_diff(self, a: dict, user_text: str) -> str:
        return self.c.diff_for(a.get("task"), a.get("path") or "")

    def _answer_approval(self, a: dict, user_text: str) -> str:
        approve = bool(a.get("approve"))
        if approve and not says_yes(user_text):
            return "Not approved: the user's words weren't a clear yes. Ask them plainly: yes or no?"
        if not approve and not says_no(user_text) and says_yes(user_text):
            return "The user seems to have said yes; check again before denying."
        task, msg = self.c.answer_approval(a.get("task"), approve)
        return msg if task is None else f"'{task.title}': {msg}"
