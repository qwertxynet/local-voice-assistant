"""Durable conversation memory in one SQLite file (``data/memory.db``).

What is stored:

* **turns**: every user and assistant turn, verbatim, forever (until you delete it).
  For an interrupted reply, ``content`` is what the model wrote and ``heard`` is
  what was actually spoken before the cut.
* **summaries**: rolling summaries of older stretches of turns (written by the
  summarizer when the app is idle), each with a short topic label.
* **facts**: structured memory: facts, preferences, decisions and to-dos, each
  linked to the turn it came from.
* **topics**: what the conversation was about, over time.
* **tasks / task_events**: memory for background (Hermes) tasks, kept apart
  from the chat (filled in Phase 5).

Turns, summaries and facts have FTS5 full-text indexes for retrieval. The
database is the transcript: export writes it out as Markdown.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY, started_at REAL NOT NULL, ended_at REAL);
CREATE TABLE IF NOT EXISTS turns(
    id INTEGER PRIMARY KEY, session_id INTEGER, ts REAL NOT NULL, role TEXT NOT NULL,
    content TEXT NOT NULL, heard TEXT, interrupted INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'voice', summary_id INTEGER, topic_id INTEGER);
CREATE INDEX IF NOT EXISTS turns_summary ON turns(summary_id);
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
    content, content='turns', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
    INSERT INTO turns_fts(rowid, content) VALUES (new.id, new.content); END;
CREATE TRIGGER IF NOT EXISTS turns_ad AFTER DELETE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, content) VALUES ('delete', old.id, old.content); END;
CREATE TRIGGER IF NOT EXISTS turns_au AFTER UPDATE OF content ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, content) VALUES ('delete', old.id, old.content);
    INSERT INTO turns_fts(rowid, content) VALUES (new.id, new.content); END;
CREATE TABLE IF NOT EXISTS summaries(
    id INTEGER PRIMARY KEY, first_turn INTEGER NOT NULL, last_turn INTEGER NOT NULL,
    ts_start REAL NOT NULL, ts_end REAL NOT NULL, text TEXT NOT NULL, topic TEXT, created_at REAL NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS summaries_fts USING fts5(
    text, content='summaries', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS summaries_ai AFTER INSERT ON summaries BEGIN
    INSERT INTO summaries_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS summaries_ad AFTER DELETE ON summaries BEGIN
    INSERT INTO summaries_fts(summaries_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TABLE IF NOT EXISTS facts(
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL, source_turn INTEGER,
    created_at REAL NOT NULL, updated_at REAL NOT NULL, status TEXT NOT NULL DEFAULT 'active',
    origin TEXT NOT NULL DEFAULT 'auto');
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    text, content='facts', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE OF text ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO facts_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TABLE IF NOT EXISTS topics(
    id INTEGER PRIMARY KEY, label TEXT NOT NULL, first_turn INTEGER, last_turn INTEGER,
    started_at REAL NOT NULL, last_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS tasks(
    id TEXT PRIMARY KEY, title TEXT NOT NULL, state TEXT NOT NULL,
    created_at REAL NOT NULL, updated_at REAL NOT NULL, detail TEXT, run_id TEXT);
CREATE TABLE IF NOT EXISTS task_events(
    id INTEGER PRIMARY KEY, task_id TEXT NOT NULL, ts REAL NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL);
"""

ACTIVE_TASK_STATES = ("proposed", "queued", "running", "waiting_approval", "stopping")
_STOP = set("""a an and are as at be but by can could did do does for from had has have how i i'm im
in is it its just me my of on or our so that the their them then there they this to was we were
what when where which who why will with would you your yeah yes no okay ok um uh like know think
about really get got want go going tell said say talk talked discuss discussed remember""".split())


@dataclass
class TurnRow:
    id: int
    ts: float
    role: str
    content: str
    heard: str | None
    interrupted: bool
    source: str

    @property
    def effective(self) -> str:
        """What the conversation actually contained (an interrupted reply = what was heard)."""
        if self.role == "assistant" and self.interrupted and self.heard is not None:
            return (self.heard + " [cut off]") if self.heard else ""
        return self.content


def query_terms(text: str) -> list[str]:
    """Meaningful words of a message (no filler), in order, without repeats."""
    seen, terms = set(), []
    for w in re.findall(r"[A-Za-z0-9']+", text.lower()):
        w = w.replace("'", "")
        if len(w) > 2 and w not in _STOP and w not in seen:
            seen.add(w)
            terms.append(w)
    return terms


def fts_query(text: str, max_terms: int = 8, terms: list[str] | None = None) -> str | None:
    """Turn free text (or given terms) into a safe FTS5 OR-query."""
    terms = query_terms(text) if terms is None else terms
    return " OR ".join(f'"{w}"' for w in terms[:max_terms]) or None


def fmt_ts(ts: float, with_day: bool = True) -> str:
    d = datetime.fromtimestamp(ts)
    return d.strftime("%a %d %b %Y, %H:%M") if with_day else d.strftime("%H:%M")


class MemoryStore:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.executescript(SCHEMA)
            cols = {r["name"] for r in self._db.execute("PRAGMA table_info(tasks)")}
            if "run_id" not in cols:      # added in Phase 6 (re-attach after a restart)
                self._db.execute("ALTER TABLE tasks ADD COLUMN run_id TEXT")
            ecols = {r["name"] for r in self._db.execute("PRAGMA table_info(task_events)")}
            tcols = {r["name"] for r in self._db.execute("PRAGMA table_info(tasks)")}
            if "computer" not in tcols:   # two Hermes workers (2026-12-18): which laptop runs the task
                self._db.execute("ALTER TABLE tasks ADD COLUMN computer TEXT NOT NULL DEFAULT '3520'")
            if "source" not in ecols:     # live journal (2026-12-18): who did it + structured details
                self._db.execute("ALTER TABLE task_events ADD COLUMN source TEXT NOT NULL DEFAULT 'hermes'")
                self._db.execute("ALTER TABLE task_events ADD COLUMN meta TEXT NOT NULL DEFAULT '{}'")
        self.session_id: int | None = None
        self.closed = False

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            if self.session_id is not None:
                self._db.execute("UPDATE sessions SET ended_at=? WHERE id=?", (time.time(), self.session_id))
            self._db.close()

    # After close() (app shutting down) late callers get empty results instead of errors.
    def _q(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self._lock:
            if self.closed:
                return []
            return self._db.execute(sql, args).fetchall()

    def _x(self, sql: str, args=()) -> int:
        with self._lock:
            if self.closed:
                return 0
            return self._db.execute(sql, args).lastrowid

    # -- sessions & turns ---------------------------------------------------------
    def start_session(self) -> int:
        self.session_id = self._x("INSERT INTO sessions(started_at) VALUES (?)", (time.time(),))
        return self.session_id

    def add_turn(self, role: str, content: str, source: str = "voice", ts: float | None = None) -> int:
        return self._x("INSERT INTO turns(session_id, ts, role, content, source) VALUES (?,?,?,?,?)",
                       (self.session_id, ts or time.time(), role, content, source))

    def update_turn_content(self, turn_id: int, content: str) -> None:
        self._x("UPDATE turns SET content=? WHERE id=?", (content, turn_id))

    def set_heard(self, turn_id: int, heard: str) -> None:
        self._x("UPDATE turns SET heard=?, interrupted=1 WHERE id=?", (heard, turn_id))

    @staticmethod
    def _row(r) -> TurnRow:
        return TurnRow(r["id"], r["ts"], r["role"], r["content"], r["heard"], bool(r["interrupted"]), r["source"])

    def get_turn(self, turn_id: int) -> TurnRow | None:
        r = self._q("SELECT * FROM turns WHERE id=?", (turn_id,))
        return self._row(r[0]) if r else None

    def turn_count(self) -> int:
        return (self._q("SELECT COUNT(*) FROM turns") or [[0]])[0][0]

    def recent_turns(self, max_chars: int, limit: int = 400) -> list[TurnRow]:
        """Newest turns that fit ``max_chars`` (effective text), oldest first."""
        out, used = [], 0
        for r in self._q("SELECT * FROM turns ORDER BY id DESC LIMIT ?", (limit,)):
            t = self._row(r)
            if not t.effective:
                continue
            used += len(t.effective) + 20
            if used > max_chars and out:
                break
            out.append(t)
        out.reverse()
        return out

    def turns_around(self, turn_id: int, before: int = 4, after: int = 4) -> list[TurnRow]:
        """A turn with its neighbours, for showing a recalled passage in context."""
        prev = self._q("SELECT * FROM turns WHERE id<? ORDER BY id DESC LIMIT ?", (turn_id, before))
        nxt = self._q("SELECT * FROM turns WHERE id>=? ORDER BY id LIMIT ?", (turn_id, after + 1))
        return [self._row(r) for r in list(reversed(prev)) + list(nxt)]

    def term_count(self, term: str) -> int:
        """In how many turns a word (stemmed) appears."""
        return (self._q("SELECT COUNT(*) FROM turns_fts WHERE turns_fts MATCH ?", (f'"{term}"',)) or [[0]])[0][0]

    def search(self, text: str, k: int = 5, before_id: int | None = None,
               terms: list[str] | None = None) -> list[TurnRow]:
        """Full-text search over all turns (best matches first)."""
        q = fts_query(text, terms=terms)
        if not q:
            return []
        sql = ("SELECT t.* FROM turns_fts f JOIN turns t ON t.id=f.rowid WHERE turns_fts MATCH ?"
               + (" AND t.id < ?" if before_id else "") + " ORDER BY bm25(turns_fts) LIMIT ?")
        args = (q, before_id, k) if before_id else (q, k)
        return [self._row(r) for r in self._q(sql, args)]

    def all_turns(self, day: str | None = None) -> list[TurnRow]:
        if day:  # YYYY-MM-DD, local time
            start = datetime.strptime(day, "%Y-%m-%d").timestamp()
            rows = self._q("SELECT * FROM turns WHERE ts>=? AND ts<? ORDER BY id", (start, start + 86400))
        else:
            rows = self._q("SELECT * FROM turns ORDER BY id")
        return [self._row(r) for r in rows]

    # -- summaries & topics --------------------------------------------------------
    def unsummarized_chunk(self, keep_recent_chars: int, chunk_chars: int) -> list[TurnRow]:
        """Oldest stretch of not-yet-summarized turns that has left the verbatim window,
        once it is at least ``chunk_chars`` long."""
        recent = self.recent_turns(keep_recent_chars)
        boundary = recent[0].id if recent else None
        sql = "SELECT * FROM turns WHERE summary_id IS NULL" + (" AND id < ?" if boundary else "") + " ORDER BY id"
        rows = [self._row(r) for r in self._q(sql, (boundary,) if boundary else ())]
        chunk, used = [], 0
        for t in rows:
            if not t.effective:
                continue
            chunk.append(t)
            used += len(t.effective)
            if used >= chunk_chars:
                return chunk
        return []

    def add_summary(self, turns: list[TurnRow], text: str, topic: str | None) -> int:
        with self._lock:
            sid = self._x("INSERT INTO summaries(first_turn, last_turn, ts_start, ts_end, text, topic, created_at) "
                          "VALUES (?,?,?,?,?,?,?)", (turns[0].id, turns[-1].id, turns[0].ts, turns[-1].ts,
                                                     text, topic, time.time()))
            ids = [t.id for t in turns]
            self._x(f"UPDATE turns SET summary_id=? WHERE id IN ({','.join('?' * len(ids))})", (sid, *ids))
            # also mark skipped (unheard) turns inside the range
            self._x("UPDATE turns SET summary_id=? WHERE summary_id IS NULL AND id BETWEEN ? AND ?",
                             (sid, ids[0], ids[-1]))
            if topic:
                self._track_topic(topic, turns[0], turns[-1])
            return sid

    def _track_topic(self, label: str, first: TurnRow, last: TurnRow) -> None:
        label = label.strip()[:60]
        cur = self._q("SELECT * FROM topics ORDER BY id DESC LIMIT 1")
        if cur and cur[0]["label"].lower() == label.lower():
            self._x("UPDATE topics SET last_turn=?, last_at=? WHERE id=?", (last.id, last.ts, cur[0]["id"]))
            tid = cur[0]["id"]
        else:
            tid = self._x("INSERT INTO topics(label, first_turn, last_turn, started_at, last_at) VALUES (?,?,?,?,?)",
                          (label, first.id, last.id, first.ts, last.ts))
        self._x("UPDATE turns SET topic_id=? WHERE id BETWEEN ? AND ?", (tid, first.id, last.id))

    def summaries(self, limit: int = 100) -> list[sqlite3.Row]:
        return self._q("SELECT * FROM (SELECT * FROM summaries ORDER BY id DESC LIMIT ?) ORDER BY id", (limit,))

    def search_summaries(self, text: str, k: int = 3) -> list[sqlite3.Row]:
        q = fts_query(text)
        if not q:
            return []
        return self._q("SELECT s.* FROM summaries_fts f JOIN summaries s ON s.id=f.rowid "
                       "WHERE summaries_fts MATCH ? ORDER BY bm25(summaries_fts) LIMIT ?", (q, k))

    def topics(self, limit: int = 20) -> list[sqlite3.Row]:
        return self._q("SELECT * FROM (SELECT * FROM topics ORDER BY id DESC LIMIT ?) ORDER BY id", (limit,))

    def delete_summary(self, sid: int) -> None:
        """Remove a summary; its turns stay in the transcript and are not summarized again."""
        with self._lock:
            self._x("UPDATE turns SET summary_id=-1 WHERE summary_id=?", (sid,))
            self._x("DELETE FROM summaries WHERE id=?", (sid,))

    # -- facts -----------------------------------------------------------------------
    def add_fact(self, kind: str, text: str, source_turn: int | None = None, origin: str = "auto") -> int | None:
        """Store a fact unless an active one says (nearly) the same thing. Returns its id or None."""
        text = text.strip().rstrip(".") + "."
        words = set(re.findall(r"\w+", text.lower()))
        for f in self.facts():
            other = set(re.findall(r"\w+", f["text"].lower()))
            if words and len(words & other) / len(words | other) >= 0.8:
                self._x("UPDATE facts SET updated_at=? WHERE id=?", (time.time(), f["id"]))
                return None
        now = time.time()
        return self._x("INSERT INTO facts(kind, text, source_turn, created_at, updated_at, origin) VALUES (?,?,?,?,?,?)",
                       (kind, text, source_turn, now, now, origin))

    def facts(self, include_deleted: bool = False) -> list[sqlite3.Row]:
        where = "" if include_deleted else "WHERE status='active'"
        return self._q(f"SELECT * FROM facts {where} ORDER BY id")

    def update_fact(self, fid: int, text: str) -> None:
        self._x("UPDATE facts SET text=?, updated_at=?, origin='user' WHERE id=?", (text.strip(), time.time(), fid))

    def delete_fact(self, fid: int) -> None:
        self._x("DELETE FROM facts WHERE id=?", (fid,))

    def relevant_facts(self, text: str, k: int = 12) -> list[sqlite3.Row]:
        """Facts for the prompt: all of them while there are few, else the best matches + newest."""
        allf = self.facts()
        if len(allf) <= k:
            return allf
        q = fts_query(text)
        hits = self._q("SELECT x.* FROM facts_fts f JOIN facts x ON x.id=f.rowid WHERE facts_fts MATCH ? "
                       "AND x.status='active' ORDER BY bm25(facts_fts) LIMIT ?", (q, k // 2)) if q else []
        ids = {r["id"] for r in hits}
        newest = [f for f in reversed(allf) if f["id"] not in ids][: k - len(hits)]
        return sorted(list(hits) + newest, key=lambda r: r["id"])

    # -- background tasks ----------------------------------------------------------------
    def upsert_task(self, task_id: str, title: str, state: str, detail: str | None = None,
                    run_id: str | None = None, computer: str | None = None) -> None:
        now = time.time()
        with self._lock:
            if self._q("SELECT 1 FROM tasks WHERE id=?", (task_id,)):
                self._x("UPDATE tasks SET title=?, state=?, detail=COALESCE(?, detail), "
                        "run_id=COALESCE(?, run_id), computer=COALESCE(?, computer), updated_at=? WHERE id=?",
                        (title, state, detail, run_id, computer, now, task_id))
            else:
                self._x("INSERT INTO tasks(id, title, state, created_at, updated_at, detail, run_id, computer) "
                        "VALUES (?,?,?,?,?,?,?,?)", (task_id, title, state, now, now, detail, run_id, computer or "3520"))

    def resumable_tasks(self) -> list[dict]:
        """Tasks that were running on the worker when the app last stopped."""
        marks = ",".join("?" * len(ACTIVE_TASK_STATES))
        return [dict(r) for r in self._q(
            f"SELECT * FROM tasks WHERE state IN ({marks}) AND run_id IS NOT NULL AND state != 'proposed'",
            ACTIVE_TASK_STATES)]

    def mark_stale_tasks(self, keep: tuple[str, ...] = ()) -> int:
        """After a restart, tasks the app could not re-attach to are marked 'unknown' instead of
        staying 'running' in memory forever."""
        marks = ",".join("?" * len(ACTIVE_TASK_STATES))
        rows = [r for r in self._q(f"SELECT id FROM tasks WHERE state IN ({marks})", ACTIVE_TASK_STATES)
                if r["id"] not in keep]
        for r in rows:
            self._x("UPDATE tasks SET state='unknown', updated_at=? WHERE id=?", (time.time(), r["id"]))
            self.add_task_event(r["id"], "note", "The app restarted; it no longer follows this task.")
        return len(rows)

    def add_task_event(self, task_id: str, kind: str, text: str, source: str = "hermes", meta: dict | None = None) -> None:
        self._x("INSERT INTO task_events(task_id, ts, kind, text, source, meta) VALUES (?,?,?,?,?,?)",
                (task_id, time.time(), kind, text, source, json.dumps(meta or {}, ensure_ascii=False)))

    def search_task_events(self, query: str, task_id: str | None = None, limit: int = 12) -> list[sqlite3.Row]:
        """Journal search (newest first): every word must appear in the text or its details."""
        words = [w for w in re.findall(r"[\w.\-/\\:]+", query.lower()) if len(w) > 1][:6]
        if not words:
            return []
        where = " AND ".join("(lower(text) LIKE ? OR lower(meta) LIKE ?)" for _ in words)
        args: list = [x for w in words for x in (f"%{w}%", f"%{w}%")]
        if task_id:
            where += " AND task_id=?"
            args.append(task_id)
        return self._q(f"SELECT * FROM task_events WHERE {where} ORDER BY id DESC LIMIT ?", (*args, limit))

    def active_tasks(self) -> list[sqlite3.Row]:
        marks = ",".join("?" * len(ACTIVE_TASK_STATES))
        return self._q(f"SELECT * FROM tasks WHERE state IN ({marks}) ORDER BY created_at", ACTIVE_TASK_STATES)

    def tasks(self, limit: int = 50) -> list[sqlite3.Row]:
        return self._q("SELECT * FROM tasks ORDER BY updated_at DESC LIMIT ?", (limit,))

    def task_events(self, task_id: str, limit: int = 5) -> list[sqlite3.Row]:
        return self._q("SELECT * FROM (SELECT * FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT ?) ORDER BY id",
                       (task_id, limit))

    # -- deletion & export -------------------------------------------------------------
    def delete_turn(self, turn_id: int) -> None:
        """Forget one turn: also its summary (other turns get re-summarized) and facts from it."""
        with self._lock:
            r = self._q("SELECT summary_id FROM turns WHERE id=?", (turn_id,))
            if not r:
                return
            sid = r[0]["summary_id"]
            if sid and sid > 0:
                self._x("UPDATE turns SET summary_id=NULL WHERE summary_id=?", (sid,))
                self._x("DELETE FROM summaries WHERE id=?", (sid,))
            self._x("DELETE FROM facts WHERE source_turn=?", (turn_id,))
            self._x("DELETE FROM turns WHERE id=?", (turn_id,))

    def forget_all(self) -> None:
        with self._lock:
            for t in ("turns", "summaries", "facts", "topics", "tasks", "task_events"):
                self._x(f"DELETE FROM {t}")
            self._x("VACUUM")

    def export_markdown(self, path: Path, day: str | None = None) -> int:
        turns = self.all_turns(day)
        lines, cur_day = ["# Conversation transcript", ""], None
        for t in turns:
            d = datetime.fromtimestamp(t.ts)
            if d.strftime("%Y-%m-%d") != cur_day:
                cur_day = d.strftime("%Y-%m-%d")
                lines += ["", f"## {d:%A %d %B %Y}", ""]
            who = "You" if t.role == "user" else "Assistant"
            text = t.content
            if t.interrupted and t.heard is not None:
                text = f"{t.heard} ~~{t.content[len(t.heard):].strip()}~~ *(cut off)*" if t.heard else f"~~{t.content}~~ *(not heard)*"
            lines.append(f"**{d:%H:%M:%S} {who}:** {text}  <a id=\"t{t.id}\"></a>")
            lines.append("")
        Path(path).write_text("\n".join(lines), encoding="utf-8")
        return len(turns)

    def stats(self) -> dict:
        c = lambda t: (self._q(f"SELECT COUNT(*) FROM {t}") or [[0]])[0][0]  # noqa: E731
        size = Path(self.path).stat().st_size if self.path != ":memory:" and not self.closed else 0
        return {"turns": c("turns"), "summaries": c("summaries"), "facts": c("facts WHERE status='active'"),
                "topics": c("topics"), "tasks": c("tasks"), "db_bytes": size}
