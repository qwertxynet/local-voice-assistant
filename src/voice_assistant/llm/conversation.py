"""Conversational agent: keeps recent history and streams replies from small Qwen.

One reply is generated at a time. If you say something new while it is still
replying, the current reply is cancelled (its partial text stays in history)
and the new message is answered instead. When replies are spoken, the turn
manager calls ``set_spoken`` on interruption so history keeps only what the
user actually heard, marked "[cut off]".
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from ..config import AssistantSettings, data_dir
from .ollama_client import CancelToken, ChatStats, OllamaClient, OllamaError

log = logging.getLogger(__name__)
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


@dataclass
class Turn:
    role: str            # "user" | "assistant"
    content: str
    ts: float = field(default_factory=time.time)
    interrupted: bool = False
    reply_id: int | None = None
    db_id: int | None = None        # row in the memory database
    restored: bool = False          # reloaded from memory after a restart
    sent: str | None = None         # exact text sent to the model (user turn + memory note)
    tool_calls: list | None = None  # assistant turn that called tools
    tool_name: str | None = None    # role "tool": the result of that tool

    def message(self, memory_mode: bool) -> dict:
        m = {"role": self.role, "content": self.prompt_text if memory_mode else self.content}
        if self.tool_calls:
            m["tool_calls"] = self.tool_calls
        if self.tool_name:
            m["tool_name"] = self.tool_name
        return m

    @property
    def prompt_text(self) -> str:
        return self.sent if self.sent is not None else self.content


CUT_OFF = " [cut off]"
# The reply promises Hermes action; if no tool was called, ask the model once more.
# A tool result that starts with this ends the reply with exactly the words after it (no model wording):
# for questions and confirmations the small model kept garbling ("the big Hermes on the 3591").
SAY_EXACTLY = "SAY EXACTLY: "
_PROMISE = re.compile(r"\b(I'?ll|I will|let me|I'm going to|going to)\b[^.?!]{0,40}\b(hermes|get (it|that|this) started|"
                      r"start (it|that|this|on)|start (a|the|that) (task|test|job)|get the (task|test|job) going|"
                      r"kick (it|that|this) off|stop (it|that|the)|tell (it|him)|"
                      r"(switch|change|update) (it|that|the)|ask (it|him|hermes|the big model))|"
                      r"\b(I'?m|I am) asking\b|\basking (the big model|hermes)\b", re.I)
NUDGE = ("[Note, not said by the user: you said you would act but called no tool, so nothing happened. "
         "If the user asked for work, a status, a stop, a change or approved a plan, call the right tool now. "
         "Otherwise answer only: none]")


@dataclass
class ReplyMetrics:
    reply_id: int
    model: str
    first_token_ms: float | None          # message submitted -> first token
    speech_to_first_token_ms: float | None  # end of your speech -> first token (voice turns)
    total_ms: float
    tokens_per_s: float | None
    output_tokens: int
    prompt_tokens: int
    interrupted: bool


@dataclass
class AgentCallbacks:
    on_state: Callable[[str], None] = lambda s: None                 # idle|thinking|replying|error
    on_reply_start: Callable[[int], None] = lambda rid: None
    on_token: Callable[[int, str], None] = lambda rid, chunk: None
    on_reply_done: Callable[[int, str, ReplyMetrics], None] = lambda rid, text, m: None
    on_error: Callable[[str], None] = lambda msg: None
    on_recall: Callable[[int, list], None] = lambda rid, recalled: None   # memory passages used
    on_tool: Callable[[int, str, dict, str], None] = lambda rid, name, args, result: None


@dataclass
class _Request:
    text: str
    submitted: float
    speech_end: float | None
    source: str = "voice"
    kind: str = "user"            # "user" | "event" (a background-task update to tell the user about)
    images: tuple[str, ...] = ()


def _match_learned_skills(user_text: str) -> str:
    """Match user request against ~/.hermes/skills/learned/*/SKILL.md and return matching playbooks."""
    import re as _re
    from pathlib import Path as _Path
    base = _Path.home() / ".hermes" / "skills" / "learned"
    if not base.exists() or not user_text.strip():
        return ""
    words = {w for w in _re.findall(r"[a-z0-9]{3,}", user_text.lower()) if w not in ("the", "and", "for", "with", "that", "this", "laptop", "please", "can", "you")}
    if not words:
        return ""
    matched = []
    for p in sorted(base.rglob("SKILL.md")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        header = txt[:500].lower()
        slug_words = set(_re.findall(r"[a-z0-9]{3,}", p.parent.name.lower()))
        score = len(words & slug_words) * 2 + sum(1 for w in words if w in header)
        if score >= 2:
            matched.append((score, txt[:500].strip()))
    matched.sort(key=lambda x: x[0], reverse=True)
    if not matched:
        return ""
    return "Relevant learned skill playbook:\n" + matched[0][1]

class ConversationAgent:
    def __init__(self, settings: AssistantSettings, callbacks: AgentCallbacks,
                 client: OllamaClient | None = None, metrics_path=None,
                 memory=None, memory_settings=None, tools: list[dict] | None = None,
                 tool_handler: Callable[[str, dict, str], str] | None = None, tool_rules: str = "",
                 live_note: Callable[[str], str] | None = None,
                 promise_hook: Callable[[str, str], str | None] | None = None,
                 think_first: Callable[[str], bool] | None = None):
        self.s = settings
        self.cb = callbacks
        self.client = client or OllamaClient(settings.ollama_url)
        self.history: deque[Turn] = deque()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: _Request | None = None
        self._cancel: CancelToken | None = None
        self._reply_id = 0
        self._spoken_override: dict[int, str] = {}
        self._stop = False
        self.metrics: list[ReplyMetrics] = []
        self.metrics_path = metrics_path or (data_dir() / "metrics.jsonl")
        self.memory = memory                      # MemoryStore or None (history in RAM only)
        self.ms = memory_settings
        self._last_recall: list = []
        self._anchor: Turn | None = None          # first turn of the verbatim window (memory mode)
        self.tools = tools if tool_handler else None
        self.tool_handler = tool_handler            # (name, args, latest user text) -> result text
        self.tool_rules = tool_rules if tool_handler else ""
        self.live_note = live_note          # user text -> extra fact for this message ("" for none)
        self.promise_hook = promise_hook    # (reply, user text) -> what the app did, when a reply promised a tool
        # user text -> True for requests the small model only gets right with thinking on (simple computer actions:
        # measured 0/5 clean tool calls without thinking, 5/5 with), so the first try already thinks.
        self.think_first = think_first
        self.last_prompt_chars = 0
        self.last_prompt_tokens = 0
        if memory is not None:
            self.restore()
        self._thread = threading.Thread(target=self._run, name="conversation", daemon=True)
        self._thread.start()

    # -- public API ----------------------------------------------------------
    def compact(self, keep_recent: int = 6) -> int:
        """Drop older turns from active context while preserving memory.db."""
        with self._lock:
            if len(self.history) <= keep_recent:
                return 0
            keep = list(self.history)[-max(1, keep_recent):]
            while keep and keep[0].role in ("assistant", "tool") and len(keep) > 1:
                keep.pop(0)
            dropped = len(self.history) - len(keep)
            self.history = deque(keep)
            self._anchor = keep[0] if keep else None
            return dropped

    def auto_compact_if_needed(self, prompt_tokens: int, num_ctx: int,
                               threshold: float = 0.50, keep_recent: int = 4) -> int:
        """Automatically compact older turns when prompt_tokens nears num_ctx."""
        self.last_prompt_tokens = int(prompt_tokens or 0)
        if num_ctx > 0 and self.last_prompt_tokens >= int(threshold * num_ctx):
            dropped = self.compact(keep_recent=keep_recent)
            if dropped > 0:
                log.info("Auto-compacted %d older turns (prompt_tokens=%d / %d)",
                         dropped, self.last_prompt_tokens, num_ctx)
            return dropped
        return 0

    def update_settings(self, settings: AssistantSettings) -> None:
        with self._lock:
            if settings.ollama_url != self.s.ollama_url:
                self.client = OllamaClient(settings.ollama_url)
            self.s = settings

    def restore(self) -> int:
        """Session recovery: reload the most recent turns from memory after a restart."""
        rows = [r for r in self.memory.recent_turns(self.ms.verbatim_chars) if r.role in ("user", "assistant")]
        with self._lock:
            self.history = deque(Turn(r.role, r.effective, r.ts, r.interrupted, db_id=r.id, restored=True)
                                 for r in rows)
        return len(rows)

    def submit(self, text: str, speech_end: float | None = None, source: str | None = None,
               images: list[str] | tuple[str, ...] | None = None) -> None:
        """Send a finished user message. Interrupts any reply in progress."""
        text = text.strip()
        if not text:
            return
        source = source or ("voice" if speech_end is not None else "typed")
        imgs = tuple(images) if images else ()
        with self._cv:
            if self._pending is not None and self._pending.kind == "event":
                # a user message outranks a pending announcement: the event note goes in front
                text = self._pending.text + "\n\n" + text
                self._pending = _Request(text, time.perf_counter(), speech_end, source, images=imgs)
            elif self._pending is not None:
                # two messages before we even started: answer them together
                self._pending = _Request(self._pending.text + " " + text, self._pending.submitted, speech_end,
                                         self._pending.source, images=(*self._pending.images, *imgs))
            else:
                self._pending = _Request(text, time.perf_counter(), speech_end, source, images=imgs)
            if self._cancel is not None:
                self._cancel.cancel()
            self._cv.notify()

    def announce(self, note: str) -> bool:
        """Tell the user about a background event (spoken like a normal reply).
        Only when idle: returns False if busy, so the caller can try again later."""
        with self._cv:
            if self._pending is not None or self._cancel is not None:
                return False
            self._pending = _Request(f"[Background update, not said by the user: {note} "
                                     "Tell the user briefly and naturally.]", time.perf_counter(), None,
                                     "event", kind="event")
            self._cv.notify()
            return True

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._pending is not None or self._cancel is not None

    def cancel_reply(self) -> None:
        with self._lock:
            if self._cancel is not None:
                self._cancel.cancel()

    def set_spoken(self, rid: int, spoken: str) -> None:
        """The user interrupted reply ``rid`` after hearing only ``spoken``."""
        with self._lock:
            for turn in reversed(self.history):
                if turn.reply_id == rid:
                    if self.memory is not None and turn.db_id is not None:
                        self.memory.set_heard(turn.db_id, spoken.strip())
                    if spoken.strip():
                        self._apply_spoken(turn, spoken)
                    else:  # heard nothing: as if the reply never happened
                        self.history.remove(turn)
                    return
            # still generating: applied when the reply finishes
            self._spoken_override[rid] = spoken.strip()

    def _apply_spoken(self, turn: Turn, spoken: str) -> None:
        turn.interrupted = True
        turn.content = spoken.strip() + CUT_OFF

    def forget_turn(self, db_id: int) -> None:
        """A turn was deleted from memory: drop it from the live context too."""
        with self._lock:
            self.history = deque(t for t in self.history if t.db_id != db_id)

    def clear_history(self) -> None:
        with self._lock:
            self.history.clear()

    def preload(self) -> None:
        """Load the model in the background so the first reply is quick."""
        def work():
            try:
                self.client.preload(self.s.model, self.s.keep_alive, self._options())
            except OllamaError as e:
                self.cb.on_error(str(e))
        threading.Thread(target=work, name="ollama-preload", daemon=True).start()

    def close(self) -> None:
        with self._cv:
            self._stop = True
            if self._cancel is not None:
                self._cancel.cancel()
            self._cv.notify_all()
        self._thread.join(3)

    # -- prompt --------------------------------------------------------------
    def _options(self) -> dict:
        opts = {"temperature": self.s.temperature, "num_ctx": self.s.num_ctx,
                "num_predict": self.s.max_reply_tokens}
        if self.s.num_gpu >= 0:
            opts["num_gpu"] = self.s.num_gpu
        return opts

    def build_messages(self) -> list[dict]:
        """System prompt (+ memory) + recent history, verbatim.

        With memory on, the window start only moves in jumps (to ~60% of the budget)
        instead of sliding one turn per message, so Ollama can reuse its cached prompt
        prefix between replies. Older turns are reached through summaries and recall."""
        hist = list(self.history)
        if self.memory is None:
            turns: list[Turn] = []
            budget = self.s.history_chars
            for turn in reversed(hist):
                cost = len(turn.content) + 20
                if budget - cost < 0 and turns:
                    break
                budget -= cost
                turns.append(turn)
            turns.reverse()
        else:
            budget = self.ms.verbatim_chars
            start = next((i for i, t in enumerate(hist) if t is self._anchor), None)
            if start is None or sum(len(t.prompt_text) + 20 for t in hist[start:]) > budget:
                used, start = 0, len(hist)
                while start > 0 and used + len(hist[start - 1].prompt_text) + 20 <= budget * 0.6:
                    start -= 1
                    used += len(hist[start].prompt_text) + 20
                start = min(start, len(hist) - 1) if hist else 0
            turns = hist[start:]
            # a chat must not start with an orphaned assistant or tool turn
            while turns and turns[0].role in ("assistant", "tool") and len(turns) > 1:
                turns = turns[1:]
            self._anchor = turns[0] if turns else None
        while turns and turns[0].role in ("assistant", "tool"):
            turns = turns[1:]
        msgs = [t.message(self.memory is not None) for t in turns]
        persona = self.s.persona + self.tool_rules
        if turns and turns[-1].role == "user" and turns[-1].sent is None:
            notes = []
            if self.live_note:
                extra = self.live_note(turns[-1].content)
                if extra:
                    notes.append(extra)
            skill_ctx = _match_learned_skills(turns[-1].content)
            if skill_ctx:
                notes.append(skill_ctx)
            if notes:
                msgs[-1]["content"] += "\n\n[" + "\n\n".join(notes) + "]"
        if self.memory is None:
            out = [{"role": "system", "content": persona}] + msgs
            self._last_recall = []
        else:
            from ..memory.context import build

            latest = turns[-1].content if turns and turns[-1].role == "user" else ""
            oldest = next((t.db_id for t in turns if t.db_id is not None), None)
            resend = turns[-1].sent if turns and turns[-1].role == "user" else None
            if resend is not None:
                latest = turns[-1].content      # rebuilding for the same message: same note again
                msgs[-1]["content"] = latest
            built = build(self.memory, persona, msgs, latest, self.ms, oldest)
            out, self._last_recall = built.messages, built.recalled
            if resend is not None:
                out[-1]["content"] = resend
            # Keep exactly what was sent, so the next request extends this prompt and the
            # model server can reuse its cache (needed for hybrid models like Qwen 3.5).
            if turns and turns[-1].role == "user":
                turns[-1].sent = out[-1]["content"]
        self.last_prompt_chars = sum(len(m["content"]) for m in out)
        return out

    def _add_user(self, text: str, source: str = "voice") -> None:
        last = self.history[-1] if self.history else None
        if last is not None and last.role == "user" and not last.restored and source != "event":
            # previous reply was cancelled before producing anything
            last.content = f"{last.content} {text}"
            last.sent = None
            last.ts = time.time()
            if self.memory is not None and last.db_id is not None:
                self.memory.update_turn_content(last.db_id, last.content)
        else:
            turn = Turn("user", text)
            if self.memory is not None:
                turn.db_id = self.memory.add_turn("event" if source == "event" else "user", text, source)
            self.history.append(turn)
            while len(self.history) > 400:
                self.history.popleft()

    # -- worker --------------------------------------------------------------
    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._stop and self._pending is None:
                    self._cv.wait()
                if self._stop:
                    return
                req, self._pending = self._pending, None
                self._add_user(req.text, req.source)
                self._reply_id += 1
                rid = self._reply_id
                cancel = self._cancel = CancelToken()
                messages = self.build_messages()
                recalled = self._last_recall
                model, options = self.s.model, self._options()
                client, keep_alive = self.client, self.s.keep_alive
            try:
                self._generate(rid, req, messages, model, options, client, keep_alive, cancel, recalled)
            except Exception as e:  # noqa: BLE001  never let one bad reply end the conversation for good
                log.exception("Reply %d failed unexpectedly", rid)
                self.cb.on_error(f"That reply failed ({type(e).__name__}); the assistant is still listening.")
                self.cb.on_state("idle")

    def _generate(self, rid, req, messages, model, options, client, keep_alive, cancel, recalled=()) -> None:
        self.cb.on_state("thinking")
        self.cb.on_reply_start(rid)
        if recalled:
            self.cb.on_recall(rid, list(recalled))
        spoken: list[str] = []            # everything streamed to the user, all rounds
        stats_box: list[ChatStats] = []
        first_at: float | None = None
        msgs = list(messages)
        if req.images and msgs and msgs[-1].get("role") == "user":
            msgs[-1] = {**msgs[-1], "images": list(req.images)}
        tool_turns: list[Turn] = []
        rounds, nudged, retried = 0, False, False
        latest_user = req.text if req.kind == "user" else ""

        def said_exactly() -> str | None:
            """The words a tool result asked to be said verbatim (the newest one), if any."""
            if cancel.cancelled:
                return None
            return next((t.content[len(SAY_EXACTLY):] for t in reversed(tool_turns)
                         if t.role == "tool" and t.content.startswith(SAY_EXACTLY)), None)

        def say(text: str) -> None:
            nonlocal first_at
            chunk = (" " if spoken and not spoken[-1].endswith((" ", "\n")) else "") + text
            if first_at is None:
                first_at = time.perf_counter()
                self.cb.on_state("replying")
            self.cb.on_token(rid, chunk)
            spoken.append(chunk)

        def run_tools(calls: list[dict], said: str) -> None:
            msgs.append({"role": "assistant", "content": said, "tool_calls": calls})
            tool_turns.append(Turn("assistant", said, tool_calls=calls, reply_id=rid))
            for call in calls:
                fn = call.get("function") or {}
                name, args = fn.get("name", ""), fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                try:
                    result = self.tool_handler(name, args, latest_user)
                except Exception as e:          # a broken tool must not kill the reply
                    log.exception("Tool %s failed", name)
                    result = f"The tool failed: {e}"
                shot_b64 = None
                if isinstance(result, str) and "[SCREENSHOT_B64:" in result:
                    result, _, rest = result.partition("\n[SCREENSHOT_B64:")
                    shot_b64 = rest.rstrip("]")
                msgs.append({"role": "tool", "content": result, "tool_name": name})
                if shot_b64:
                    msgs.append({
                        "role": "user",
                        "content": "Here is the screenshot you just captured. Describe what you see and check your progress directly—do not open an image viewer app.",
                        "images": [shot_b64],
                    })
                tool_turns.append(Turn("tool", result, tool_name=name, reply_id=rid))
                self.cb.on_tool(rid, name, args, result)

        think = bool(self.tools and self.think_first and latest_user and self.think_first(latest_user))
        if think:
            options = {**options, "temperature": 0.6, "num_predict": max(1500, int(options.get("num_predict") or 0))}
        base_options = options
        while True:
            calls: list[dict] = []
            parts: list[str] = []
            use_tools = self.tools if (self.tool_handler and rounds < 8) else None
            try:
                for chunk in client.chat_stream(model, msgs, options=options, keep_alive=keep_alive,
                                                cancel=cancel, on_stats=stats_box.append, tools=use_tools,
                                                on_tool_calls=calls.extend, think=think):
                    if first_at is None:
                        first_at = time.perf_counter()
                        self.cb.on_state("replying")
                    if not parts and spoken and not spoken[-1].endswith((" ", "\n")):
                        chunk = " " + chunk.lstrip()
                    parts.append(chunk)
                    self.cb.on_token(rid, chunk)
            except OllamaError as e:
                if use_tools and not parts and not retried and not cancel.cancelled and re.search(
                        r"tool call|parsing|error 500|Internal Server Error", str(e), re.I):
                    # Seen live: the small model sometimes writes a malformed tool call (always, for some
                    # phrasings) and Ollama answers 500. A cooler retry didn't fix those; a retry with thinking on
                    # made the right call 3 of 3 times (~6 s instead of ~2 s), so the one quiet retry thinks.
                    retried = True
                    think = True
                    log.info("Malformed tool call (%s); retrying once with thinking on", str(e)[:120])
                    options = {**options, "temperature": 0.6,
                               "num_predict": max(1500, int(options.get("num_predict") or 0))}
                    calls.clear()
                    continue
                log.warning("Reply failed: %s", e)
                self.cb.on_error(str(e))
            if think:                           # only the action itself thinks; the reply after it is fast again
                think, options = False, {**base_options, "temperature": self.s.temperature,
                                         "num_predict": self.s.max_reply_tokens}
            said = _THINK.sub("", "".join(parts)).strip()
            spoken.extend(parts)
            if cancel.cancelled:
                break
            if calls:
                rounds += 1
                run_tools(calls, said)
                final = said_exactly()
                if final is not None:
                    say(final)
                    said = final
                    break
                continue
            if use_tools and not nudged and rounds == 0 and _PROMISE.search(said):
                nudged = True
                probe: list[dict] = []
                try:
                    for _ in client.chat_stream(model, msgs + [{"role": "assistant", "content": said},
                                                               {"role": "user", "content": NUDGE}],
                                                options=options, keep_alive=keep_alive, cancel=cancel,
                                                tools=use_tools, on_tool_calls=probe.extend):
                        pass                     # silent: only a tool call counts
                except OllamaError:
                    probe = []
                if probe and not cancel.cancelled:
                    log.info("Reply promised action without a tool; the nudge produced %s",
                             [c.get("function", {}).get("name") for c in probe])
                    rounds += 1
                    run_tools(probe, said)
                    final = said_exactly()
                    if final is not None:
                        say(final)
                        said = final
                        break
                    continue
            if use_tools and not tool_turns and self.promise_hook and not cancel.cancelled:
                # still a promise and no tool call: let the app keep it (e.g. file the question itself)
                try:
                    result = self.promise_hook(said, latest_user)
                except Exception:
                    log.exception("promise hook failed")
                    result = None
                if result:
                    log.info("Kept an unbacked promise in the app: %s", result[:120])
                    if result.startswith(SAY_EXACTLY) and not cancel.cancelled:
                        say(result[len(SAY_EXACTLY):])  # what the app really did, in its exact words
            break

        text = _THINK.sub("", "".join(spoken)).strip()
        final_round = said if tool_turns else text
        stats = stats_box[-1] if stats_box else ChatStats(cancelled=cancel.cancelled)
        interrupted = stats.cancelled or cancel.cancelled
        with self._lock:
            heard = self._spoken_override.pop(rid, None)
            for t in tool_turns:
                self.history.append(t)
                if self.memory is not None and t.role == "tool":
                    self.memory.add_turn("event", f"[{t.tool_name}] {t.content[:600]}", "tool")
            if final_round and heard != "":
                turn = Turn("assistant", final_round, interrupted=interrupted, reply_id=rid)
                if self.memory is not None:
                    turn.db_id = self.memory.add_turn("assistant", text, "reply")
                    if heard is not None:
                        self.memory.set_heard(turn.db_id, heard)
                if heard is not None:
                    self._apply_spoken(turn, heard)
                self.history.append(turn)
            elif text and heard == "" and self.memory is not None:
                # generated but never heard: keep it in the transcript, out of the context
                db_id = self.memory.add_turn("assistant", text, "reply")
                self.memory.set_heard(db_id, "")
            self._cancel = None
            more = self._pending is not None
        m = ReplyMetrics(
            reply_id=rid, model=model,
            first_token_ms=(first_at - req.submitted) * 1000 if first_at else None,
            speech_to_first_token_ms=(first_at - req.speech_end) * 1000 if first_at and req.speech_end else None,
            total_ms=(time.perf_counter() - req.submitted) * 1000,
            tokens_per_s=stats.tokens_per_s, output_tokens=stats.output_tokens,
            prompt_tokens=stats.prompt_tokens, interrupted=interrupted,
        )
        self.metrics.append(m)
        self._log_metric(m)
        self.auto_compact_if_needed(stats.prompt_tokens, self.s.num_ctx)
        self.cb.on_reply_done(rid, text, m)
        if not more:
            self.cb.on_state("idle")

    def _log_metric(self, m: ReplyMetrics) -> None:
        rec = {"type": "llm_reply", "ts": time.time(), **{k: (round(v, 1) if isinstance(v, float) else v)
                                                          for k, v in m.__dict__.items()}}
        try:
            with open(self.metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass
