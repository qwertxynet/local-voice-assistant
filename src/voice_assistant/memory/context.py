"""Builds the prompt from memory without feeding the whole history to the model.

Layout, ordered for Ollama's prompt cache (it reuses the longest unchanged prefix):

1. system: persona + *stable* memory (facts, recent summaries, topics, active
   background tasks). Changes only when memory changes.
2. recent turns, verbatim (append-only, so the prefix keeps growing).
3. the new user message, prefixed with a *volatile* note: current time and
   earlier passages recalled for this message by full-text search.

The recalled passages are also returned, so the UI can show them as evidence
(date, time, excerpt, link to the passage).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from ..config import MemorySettings
from .store import MemoryStore, fmt_ts, query_terms


@dataclass
class Recall:
    turn_id: int
    ts: float
    role: str
    text: str


@dataclass
class BuiltContext:
    messages: list[dict]
    recalled: list[Recall] = field(default_factory=list)
    memory_chars: int = 0


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def stable_block(store: MemoryStore, query: str, s: MemorySettings, budget: int) -> str:
    facts = [f"- [{f['kind']}] {f['text']}" for f in store.facts()[-s.facts_k:]]
    sums = [f"- [{fmt_ts(r['ts_start'])}–{fmt_ts(r['ts_end'], False)}] {r['text']}"
            for r in store.summaries(s.summaries_k)]
    tops = store.topics(12)
    topics = ("Topics so far: " + "; ".join(f"{t['label']} ({fmt_ts(t['started_at'], False)})" for t in tops)
              if tops else "")
    tasks = []
    for t in store.active_tasks():
        ev = store.task_events(t["id"], 1)
        tasks.append(f"- {t['title']} [{t['state']}]." + (f" Latest: {ev[-1]['text']}" if ev else ""))

    def render() -> str:
        parts = []
        if facts:
            parts.append("What you know about the user (from earlier conversations; trust these over guesses):\n"
                         + "\n".join(facts))
        if sums:
            parts.append("Summaries of earlier parts of the conversation (oldest first):\n" + "\n".join(sums))
        if topics:
            parts.append(topics)
        if tasks:
            parts.append("Background tasks you are running for the user:\n" + "\n".join(tasks))
        return "\n\n".join(parts)

    text = render()
    while len(text) > budget and (sums or facts):  # oldest summaries go first, then oldest facts
        (sums if sums else facts).pop(0)
        text = render()
    return text[:budget]


_MEMORY_Q = re.compile(r"\b(remember|recall|forgot|forget|did (we|i|you)|have (we|i)|told you|tell you|mention|"
                       r"talked? about|said|last (time|week|night)|earlier|before|ago|yesterday)\b", re.I)


def is_memory_question(text: str) -> bool:
    return bool(_MEMORY_Q.search(text))


def specific_terms(store: MemoryStore, text: str) -> list[str]:
    """Words of the message that are rare in the conversation (names, places, projects).
    Common words would recall something for every message and bloat the prompt."""
    limit = max(4, store.turn_count() // 100)
    return [w for w in query_terms(text) if 0 < store.term_count(w) <= limit]


def recall(store: MemoryStore, query: str, s: MemorySettings, before_id: int | None,
           budget: int) -> tuple[str, list[Recall]]:
    """Earlier passages relevant to ``query`` that are not already in the verbatim window.

    Runs for questions about the past (all words) and for messages with specific words."""
    memory_q = is_memory_question(query)
    terms = query_terms(query) if memory_q else specific_terms(store, query)
    hits = store.search(query, k=s.recall_k * 2, before_id=before_id, terms=terms) if terms else []
    out: list[Recall] = []
    lines: list[str] = []
    used = 0
    if terms:  # older facts that match but are not in the (newest) stable block
        stable_ids = {f["id"] for f in store.facts()[-s.facts_k:]}
        for f in store.relevant_facts(" ".join(terms), s.facts_k // 2):
            if f["id"] not in stable_ids:
                lines.append(f"- [remembered {f['kind']}] {f['text']}")
                used += len(lines[-1])
    for t in hits:
        text = t.effective
        if not text:
            continue
        who = "The user said" if t.role == "user" else "You said"
        line = f'- [{fmt_ts(t.ts)}] {who}: "{_clip(text, 180)}"'
        if used + len(line) > budget:
            break
        lines.append(line)
        out.append(Recall(t.id, t.ts, t.role, text))
        used += len(line)
        if len(out) >= s.recall_k:
            break
    if not lines:
        if memory_q and not (terms and store.search(query, k=1, terms=terms)):
            return ("MEMORY CHECK: there is no record of this anywhere in your memory. You do NOT remember it. "
                    "Say so plainly (for example: \"Nope, I've got nothing on that.\") and ask them to fill you in. "
                    "Do not make anything up."), []
        return "", []
    return ("From your memory (use only if it answers the user; don't comment on it otherwise; "
            "say when it was said; if it doesn't cover what they ask about the past, say you don't remember):\n"
            + "\n".join(lines)), out


def build(store: MemoryStore, persona: str, recent: list[dict], latest_user: str, s: MemorySettings,
          oldest_recent_id: int | None, now: float | None = None) -> BuiltContext:
    """``recent``: verbatim turns (role/content) already trimmed to the budget, ending with
    the latest user message. ``oldest_recent_id``: db id of the first of them."""
    stable = stable_block(store, latest_user, s, int(s.memory_chars * 0.65))
    note, recalled = recall(store, latest_user, s, oldest_recent_id, s.memory_chars - len(stable))
    system = persona + ("\n\n" + stable if stable else "")
    msgs = [{"role": "system", "content": system}] + [dict(m) for m in recent]
    when = time.strftime("%a %d %b %Y %H:%M", time.localtime(now or time.time()))
    # after the user's words: small models follow what comes last. Kept short: it stays in the context.
    tail = f"\n\n[Note, not said by the user. Now: {when}."
    tail += ("\n" + note + "]") if note else "]"
    if msgs[-1]["role"] == "user":
        msgs[-1]["content"] = msgs[-1]["content"] + tail
    return BuiltContext(msgs, recalled, len(stable) + len(note))
