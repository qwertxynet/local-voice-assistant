"""Minimal streaming Ollama client (stdlib only, no extra dependencies).

Only uses documented Ollama endpoints: /api/chat, /api/tags, /api/ps,
/api/version. A generation can be cancelled from another thread; cancelling
closes the HTTP stream, which makes Ollama stop generating.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterator


class OllamaError(RuntimeError):
    pass


@dataclass
class ChatStats:
    first_token_s: float | None = None     # request sent -> first content token
    total_s: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    tokens_per_s: float | None = None      # from Ollama's own eval timing
    load_s: float = 0.0
    done_reason: str = ""
    cancelled: bool = False


@dataclass
class CancelToken:
    _event: threading.Event = field(default_factory=threading.Event)
    _response: object = None

    def cancel(self) -> None:
        self._event.set()
        resp = self._response
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    # -- simple GETs ---------------------------------------------------------
    def _get(self, path: str, timeout: float = 5.0) -> dict:
        try:
            with urllib.request.urlopen(self.base_url + path, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise OllamaError(f"Ollama not reachable at {self.base_url}: {e}") from e

    def version(self) -> str:
        return self._get("/api/version").get("version", "?")

    def list_models(self) -> list[str]:
        return sorted(m["name"] for m in self._get("/api/tags").get("models", []))

    def running(self) -> list[dict]:
        return self._get("/api/ps").get("models", [])

    # -- chat ----------------------------------------------------------------
    def chat_stream(self, model: str, messages: list[dict], *, options: dict | None = None,
                    think: bool = False, keep_alive: str = "30m",
                    cancel: CancelToken | None = None,
                    on_stats: Callable[[ChatStats], None] | None = None,
                    format: dict | str | None = None, tools: list[dict] | None = None,
                    on_tool_calls: Callable[[list[dict]], None] | None = None) -> Iterator[str]:
        """Yields content chunks as they arrive. Calls ``on_stats`` at the end.
        ``format``: "json" or a JSON schema (Ollama structured outputs).
        ``tools``: function definitions; calls the model makes go to ``on_tool_calls``."""
        body = {"model": model, "messages": messages, "stream": True, "think": think,
                "keep_alive": keep_alive}
        if options:
            body["options"] = options
        if format is not None:
            body["format"] = format
        if tools:
            body["tools"] = tools
        from .. import logs
        logs.prompt("chat model" if tools else ("structured" if format is not None else "chat model"), model,
                    {"messages": messages, **({"tools": [t["function"]["name"] for t in tools]} if tools else {})})
        req = urllib.request.Request(
            self.base_url + "/api/chat", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        stats = ChatStats()
        t0 = time.perf_counter()
        cancel = cancel or CancelToken()
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise OllamaError(f"Ollama error {e.code}: {detail}") from e
        except (urllib.error.URLError, OSError) as e:
            raise OllamaError(f"Ollama not reachable at {self.base_url}: {e}") from e
        cancel._response = resp
        try:
            if cancel.cancelled:
                stats.cancelled = True
                return
            for raw in resp:
                if cancel.cancelled:
                    stats.cancelled = True
                    return
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if "error" in msg:
                    raise OllamaError(f"Ollama: {msg['error']}")
                calls = (msg.get("message") or {}).get("tool_calls")
                if calls and on_tool_calls:
                    on_tool_calls(calls)
                chunk = (msg.get("message") or {}).get("content", "")
                if chunk:
                    if stats.first_token_s is None:
                        stats.first_token_s = time.perf_counter() - t0
                    yield chunk
                if msg.get("done"):
                    stats.prompt_tokens = msg.get("prompt_eval_count", 0)
                    stats.output_tokens = msg.get("eval_count", 0)
                    ed = msg.get("eval_duration", 0)
                    if ed and stats.output_tokens:
                        stats.tokens_per_s = stats.output_tokens / (ed / 1e9)
                    stats.load_s = msg.get("load_duration", 0) / 1e9
                    stats.done_reason = msg.get("done_reason", "")
                    break
        except (OSError, ValueError, AttributeError) as e:
            # AttributeError: interrupting closes the response from another thread mid-read, and
            # http.client then fails on its closed file (seen live: it killed the conversation thread)
            if cancel.cancelled:
                stats.cancelled = True
                return
            raise OllamaError(f"Ollama stream failed: {e}") from e
        finally:
            # closing the response can end iteration quietly instead of raising
            if cancel.cancelled and not stats.done_reason:
                stats.cancelled = True
            stats.total_s = time.perf_counter() - t0
            try:
                resp.close()
            except Exception:
                pass
            if on_stats:
                on_stats(stats)

    def chat_json(self, model: str, messages: list[dict], schema: dict, *, options: dict | None = None,
                  keep_alive: str = "30m", cancel: CancelToken | None = None) -> dict:
        """One structured (JSON-schema) reply, cancellable. Raises OllamaError on bad output."""
        text = "".join(self.chat_stream(model, messages, options=options, keep_alive=keep_alive,
                                        cancel=cancel, format=schema))
        if cancel is not None and cancel.cancelled:
            raise OllamaError("cancelled")
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise OllamaError(f"Model returned invalid JSON: {text[:200]!r}") from e

    def preload(self, model: str, keep_alive: str = "30m", options: dict | None = None) -> None:
        """Load the model into memory without generating (empty message list)."""
        body = {"model": model, "messages": [], "keep_alive": keep_alive, "stream": False}
        if options:
            body["options"] = options
        req = urllib.request.Request(self.base_url + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                r.read()
        except (urllib.error.URLError, OSError) as e:
            raise OllamaError(f"Could not load {model}: {e}") from e
