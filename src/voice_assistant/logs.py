"""Live log view: four channels kept in memory (last 1,000 lines each), shown live on the phone and
the laptop, saved to a text file only when the user presses Save.

  assistant  this app's own log (what it heard, replies, tools, phone, errors)
  hermes     Hermes's agent log on the worker laptop (read through the model service)
  models     what Ollama is doing on each laptop (loaded models, context, memory)
  prompts    the full text sent to the chat model, to Hermes and in Hermes Direct
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

CHANNELS = ("assistant", "hermes", "models", "prompts")
FILES = {"assistant": "assistant_log.txt", "hermes": "hermes_log.txt", "models": "model_log.txt",
         "prompts": "rawprompt_log.txt"}
KEEP = 1000            # kept (and saved); the views show the last 500

_hub: "LogHub | None" = None


def prompt(source: str, model: str, payload) -> None:
    """Record a raw prompt (a no-op until a hub is installed)."""
    if _hub is not None:
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=1)
        _hub.add("prompts", f"── {source} → {model or 'default'} ({len(text):,} chars)\n{text}")


def model_event(label: str, text: str) -> None:
    if _hub is not None:
        from .fasttools import redact
        _hub.add("models", f"{label} │ {redact(text)}")


class LogHub:
    def __init__(self):
        self.lines = {c: deque(maxlen=KEEP) for c in CHANNELS}
        self._subs: list[Callable[[str, list[dict]], None]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.crew_activity = None

    def install(self) -> "LogHub":
        global _hub
        _hub = self
        handler = _Handler(self)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logging.getLogger("voice_assistant").addHandler(handler)
        return self

    def add(self, channel: str, text: str) -> None:
        entry = {"t": time.time(), "text": text}
        with self._lock:
            self.lines[channel].append(entry)
            subs = list(self._subs)
        for fn in subs:
            try:
                fn(channel, [entry])
            except Exception:  # noqa: BLE001 - a broken view mustn't break logging
                pass

    def recent(self, channel: str, n: int = 500) -> list[dict]:
        with self._lock:
            return list(self.lines[channel])[-n:]

    def subscribe(self, fn: Callable[[str, list[dict]], None]) -> Callable[[], None]:
        with self._lock:
            self._subs.append(fn)
        return lambda: self._subs.remove(fn) if fn in self._subs else None

    def save(self, channel: str, folder: Path) -> Path:
        path = Path(folder) / FILES[channel]
        with self._lock:
            entries = list(self.lines[channel])
        path.write_text("\n".join(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(e['t']))}  {e['text']}"
                                  for e in entries) + "\n", encoding="utf-8")
        return path

    # -- pollers: Hermes's log and model activity ----------------------------------------------
    def start_polling(self, remote_fn: Callable[[], object], local=None, hermes_every: float = 1.5,
                      models_every: float = 5.0, local_hermes_log=None) -> None:
        """local_hermes_log: the agent log of Hermes on this laptop (the 3591), followed as a file;
        its lines go to the same "hermes" channel, marked "3591 │"."""
        self._stop = threading.Event()

        def local_hermes_loop():
            path, pos = local_hermes_log, None
            while not self._stop.wait(hermes_every):
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                if pos is None or size < pos:     # first look, or the log was rotated: start at its end
                    pos = size if pos is None else 0
                    continue
                if size == pos:
                    continue
                with open(path, "rb") as f:
                    f.seek(pos)
                    chunk = f.read(min(size - pos, 1 << 20))
                cut = chunk.rfind(b"\n") + 1      # only whole lines
                pos += cut
                for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                    if line and not any(x in line for x in ("GET /health", "GET /v1/models", "read pool stats")):
                        self.add("hermes", "3591 │ " + line)

        def hermes_loop():
            offset, err = -1, ""
            while not self._stop.wait(hermes_every):
                r = remote_fn()
                if r is None:
                    continue
                if self.crew_activity and getattr(r, "advisor_bridge", False):
                    try:
                        self.crew_activity(r.crew_activity())
                    except Exception:
                        logging.getLogger(__name__).debug("IRC activity unavailable", exc_info=True)
                try:
                    offset, lines = r.hermes_logs(offset)
                    err = ""
                    for line in lines:
                        if not any(x in line for x in ("GET /health", "GET /v1/models", "read pool stats")):
                            self.add("hermes", line)
                except Exception as e:  # noqa: BLE001
                    if str(e) != err:
                        err = str(e)
                        self.add("hermes", f"(can't read Hermes's log: {e})")

        def models_loop():
            last = {}
            while not self._stop.is_set():
                for label, src in (("this laptop", local), ("worker laptop", remote_fn())):
                    if src is None:
                        continue
                    try:
                        a = src.activity()
                        loaded = ", ".join(f"{m['name']} ({m['size_gb']} GB, context {m['context']:,})"
                                           for m in a["loaded"]) or "nothing loaded"
                        text = f"{label}: {loaded} · {a['free_ram_gb']} of {a['total_ram_gb']:.0f} GB free"
                        state = (loaded, round(a["free_ram_gb"]))
                    except Exception as e:  # noqa: BLE001
                        text, state = f"{label}: can't check ({e})", ("err", str(e))
                    if last.get(label) != state:
                        last[label] = state
                        self.add("models", text)
                self._stop.wait(models_every)

        loops = [(hermes_loop, "log-hermes"), (models_loop, "log-models")]
        if local_hermes_log is not None:
            loops.append((local_hermes_loop, "log-hermes-3591"))
        for fn, name in loops:
            threading.Thread(target=fn, name=name, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()


class _Handler(logging.Handler):
    def __init__(self, hub: LogHub):
        super().__init__(logging.INFO)
        self.hub = hub

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.endswith("httpx") or "HTTP Request" in record.getMessage():
            return
        try:
            self.hub.add("assistant", self.format(record))
        except Exception:  # noqa: BLE001
            pass
