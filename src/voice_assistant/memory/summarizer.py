"""Background summarizer: turns older conversation into summaries, facts and topics.

It only runs when the app is idle (nobody talking, nothing generating or
speaking) and is cancelled the moment you start talking, so it never delays a
reply. It uses the same small model through Ollama's structured outputs.

Only things the *user* said become facts: the assistant can be wrong, and its
claims must not turn into "memories".
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from ..config import AssistantSettings, MemorySettings
from ..llm.ollama_client import CancelToken, OllamaClient, OllamaError
from .store import MemoryStore, fmt_ts

log = logging.getLogger(__name__)

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "topic": {"type": "string"},
        "facts": {"type": "array", "items": {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["fact", "preference", "decision", "todo"]},
                           "text": {"type": "string"},
                           "turn": {"type": "integer"}},
            "required": ["kind", "text", "turn"]}},
    },
    "required": ["summary", "topic", "facts"],
}

SYSTEM = """You maintain the long-term memory of a personal voice assistant.
You get a stretch of conversation between the user and the assistant. Each line starts with a turn number.
Return JSON with:
- "summary": 2 to 5 plain sentences, third person ("The user..."). Keep every name, number, date, time,
  place, decision, commitment, and open question. Note when the user changed their mind. Skip small talk.
- "topic": 2 to 5 words naming what this stretch was mainly about.
- "facts": durable things worth remembering for weeks: facts about the user, their people, projects and plans,
  their preferences, decisions they made, and things they want to do (todo). Each one a standalone sentence
  that makes sense without the conversation, with the turn number it came from.
  Only use what the USER said or clearly confirmed. Never turn the assistant's claims, guesses or advice into facts.
  Use an empty list if there is nothing durable."""


def format_chunk(turns) -> str:
    lines = []
    for t in turns:
        who = {"user": "User", "assistant": "Assistant"}.get(t.role, "Event")
        lines.append(f"[{t.id}] {fmt_ts(t.ts, False)} {who}: {t.effective}")
    return "\n".join(lines)


class Summarizer:
    def __init__(self, store: MemoryStore, assistant: AssistantSettings, settings: MemorySettings,
                 is_busy: Callable[[], bool] = lambda: False, client: OllamaClient | None = None,
                 on_update: Callable[[], None] = lambda: None):
        self.store = store
        self.a = assistant
        self.s = settings
        self.is_busy = is_busy
        self.client = client or OllamaClient(assistant.ollama_url, timeout=300)
        self.on_update = on_update
        self._wake = threading.Event()
        self._stop = False
        self._cancel: CancelToken | None = None
        self._last_activity = time.monotonic()
        self.runs = 0
        self.failures = 0
        self._thread = threading.Thread(target=self._run, name="summarizer", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop = True
        self.cancel()
        self._wake.set()
        self._thread.join(3)

    def activity(self) -> None:
        """Something happened (speech, a message): back off, and cancel a summary in progress."""
        self._last_activity = time.monotonic()
        self.cancel()

    def poke(self) -> None:
        self._wake.set()

    def cancel(self) -> None:
        c = self._cancel
        if c is not None:
            c.cancel()

    def _idle(self) -> bool:
        return (not self.is_busy()) and time.monotonic() - self._last_activity >= self.s.summarize_when_idle_s

    def _run(self) -> None:
        while not self._stop:
            self._wake.wait(timeout=5.0)
            self._wake.clear()
            while not self._stop and self._idle():
                if not self.run_once():
                    break

    def run_once(self) -> bool:
        """Summarize the next stretch if one is due. Returns True if it wrote a summary."""
        turns = self.store.unsummarized_chunk(self.s.verbatim_chars, self.s.summarize_chunk_chars)
        if not turns:
            return False
        cancel = self._cancel = CancelToken()
        watcher = threading.Thread(target=self._watch, args=(cancel,), daemon=True)
        watcher.start()
        t0 = time.perf_counter()
        try:
            out = self.client.chat_json(
                self.a.model,
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": format_chunk(turns)}],
                SCHEMA, options={"temperature": 0.2, "num_ctx": self.a.num_ctx, "num_predict": 600,
                                 **({"num_gpu": self.a.num_gpu} if self.a.num_gpu >= 0 else {})},
                keep_alive=self.a.keep_alive, cancel=cancel)
        except OllamaError as e:
            if not cancel.cancelled:
                self.failures += 1
                log.warning("Summary failed: %s", e)
            return False
        finally:
            self._cancel = None
        summary = (out.get("summary") or "").strip()
        if not summary:
            self.failures += 1
            return False
        valid_ids = {t.id for t in turns}
        sid = self.store.add_summary(turns, summary, (out.get("topic") or "").strip() or None)
        added = 0
        for f in out.get("facts") or []:
            text = (f.get("text") or "").strip()
            src = f.get("turn") if f.get("turn") in valid_ids else None
            if text and self.store.add_fact(f.get("kind") or "fact", text, src):
                added += 1
        self.runs += 1
        log.info("Summary %d: %d turns in %.1fs, topic %r, %d new facts", sid, len(turns),
                 time.perf_counter() - t0, out.get("topic"), added)
        self.on_update()
        return True

    def _watch(self, cancel: CancelToken) -> None:
        while self._cancel is cancel and not cancel.cancelled:
            if self.is_busy():
                cancel.cancel()
                return
            time.sleep(0.1)
