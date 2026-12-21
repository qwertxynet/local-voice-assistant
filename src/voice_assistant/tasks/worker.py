"""Connection to the background worker (Hermes Agent's HTTP API).

Built only on endpoints verified in Hermes v1.0.5 (docs + source,
gateway/platforms/api_server_runs.py):

  POST /v1/runs                     {"input", "instructions"?, "session_id"?, "model"?, "model_options"?}
                                    -> 202 {"run_id", "status"}   (model_options.reasoning: {"effort"} or
                                    {"enabled": false}, parsed in Hermes's gateway/platforms/api_server.py)
  GET  /v1/runs/{id}                status (incl. "status", "last_event")
  GET  /v1/runs/{id}/events         SSE: "id: <seq>\\ndata: <json>\\n\\n"; resume with Last-Event-ID
  POST /v1/runs/{id}/stop           -> {"status": "stopping"}
  POST /v1/runs/{id}/approval       {"choice": once|session|always|deny, "request_id"?}
  POST /v1/runs/{id}/steer          {"input": "..."}
  GET  /health
  Auth: "Authorization: Bearer <API_SERVER_KEY>"

Event names seen in that code: run.queued, message.delta, message.interim,
tool.started {tool, preview}, tool.completed {tool, duration, error, preview},
reasoning.available, subagent.start/complete, approval.request {command?,
description?, choices, request_id?}, approval.responded, replay.truncated,
run.completed / run.failed / run.cancelled / run.interrupted.

The same class is used whether Hermes runs on this laptop or the other one
(the URL differs), so local and remote execution share one interface.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Protocol

log = logging.getLogger(__name__)

TERMINAL_EVENTS = {"run.completed", "run.failed", "run.cancelled", "run.interrupted"}


class WorkerError(RuntimeError):
    pass


class Worker(Protocol):
    def health(self) -> tuple[bool, str]: ...
    def start(self, prompt: str, instructions: str, on_event: Callable[[dict], None]) -> str: ...
    def follow(self, run_id: str, on_event: Callable[[dict], None]) -> None: ...
    def stop(self, run_id: str) -> None: ...
    def approve(self, run_id: str, choice: str, request_id: str | None = None) -> None: ...
    def steer(self, run_id: str, text: str) -> None: ...
    def close(self) -> None: ...


class HermesWorker:
    def __init__(self, base_url: str, api_key: str, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._closed = False
        self._threads: list[threading.Thread] = []

    # -- HTTP --------------------------------------------------------------------
    def _request(self, method: str, path: str, body: dict | None = None, timeout: float | None = None):
        req = urllib.request.Request(
            self.base_url + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                raw = r.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise WorkerError(f"Hermes {method} {path}: HTTP {e.code} {detail}") from e
        except (urllib.error.URLError, OSError) as e:
            raise WorkerError(f"Hermes not reachable at {self.base_url}: {e}") from e

    def health(self) -> tuple[bool, str]:
        """Reachable AND the key is accepted (/health alone needs no key)."""
        try:
            self._request("GET", "/health", timeout=4)
        except WorkerError as e:
            return False, f"Can't reach Hermes at {self.base_url}: {e}"
        try:
            self._request("GET", "/v1/models", timeout=4)
        except WorkerError as e:
            return False, f"Hermes is up but refused the app's key: {e}"
        return True, f"Connected to {self.base_url}"

    def start(self, prompt: str, instructions: str, on_event: Callable[[dict], None],
              model: str = "", effort: str = "", history: list[dict] | None = None, source: str = "Hermes task") -> str:
        body = {"input": prompt}
        if instructions:
            body["instructions"] = instructions
        if history:
            body["conversation_history"] = history
        if model:
            body["model"] = model
        if effort:
            body["model_options"] = {"reasoning": {"enabled": False} if effort == "none" else {"effort": effort}}
        from .. import logs
        logs.prompt(source, model, body)
        r = self._request("POST", "/v1/runs", body)
        run_id = r.get("run_id")
        if not run_id:
            raise WorkerError(f"Hermes did not return a run id: {r}")
        self.follow(run_id, on_event)
        return run_id

    def follow(self, run_id: str, on_event: Callable[[dict], None]) -> None:
        """Stream a run's events (from the start; Hermes replays what it still has)."""
        t = threading.Thread(target=self._follow, args=(run_id, on_event), name=f"hermes-{run_id[:8]}", daemon=True)
        t.start()
        self._threads.append(t)

    def stop(self, run_id: str) -> None:
        self._request("POST", f"/v1/runs/{run_id}/stop", {})

    def approve(self, run_id: str, choice: str, request_id: str | None = None) -> None:
        """Answer the run's pending approval. Hermes gateways with a session authority (the default
        in v1.0.5) want exactly {request_id, execution_generation, choice}, taken from the run's
        status (pending_controls); older ones take {choice[, request_id]}."""
        st = self.status(run_id)
        if "execution_generation" in st:
            prompts = [p for p in st.get("pending_controls") or [] if p.get("kind") == "approval"]
            match = [p for p in prompts if request_id and p.get("prompt_id") == request_id] or prompts
            if not match:
                raise WorkerError("Hermes has no approval waiting for this task any more (it may have timed out).")
            body = {"request_id": match[0]["prompt_id"], "execution_generation": st["execution_generation"],
                    "choice": choice}
        else:
            body = {"choice": choice}
            if request_id:
                body["request_id"] = request_id
        self._request("POST", f"/v1/runs/{run_id}/approval", body)

    def steer(self, run_id: str, text: str) -> None:
        self._request("POST", f"/v1/runs/{run_id}/steer", {"input": text})

    def status(self, run_id: str) -> dict:
        return self._request("GET", f"/v1/runs/{run_id}")

    def close(self) -> None:
        self._closed = True

    # -- event stream ---------------------------------------------------------------
    def _follow(self, run_id: str, on_event: Callable[[dict], None]) -> None:
        """Read the run's SSE stream until a terminal event; reconnect with Last-Event-ID."""
        last_seq: int | None = None
        delay = 1.0
        while not self._closed:
            try:
                for event in self._stream(run_id, last_seq):
                    if "seq" in event:
                        last_seq = int(event["seq"])
                    delay = 1.0
                    on_event(event)
                    if event.get("event") in TERMINAL_EVENTS:
                        return
                # stream closed without a terminal event: ask for the status
                st = self.status(run_id)
                if st.get("status") in ("completed", "failed", "cancelled", "interrupted"):
                    on_event({"event": f"run.{st['status']}", "run_id": run_id, "from_status": True, **st})
                    return
            except WorkerError as e:
                if "HTTP 404" in str(e):
                    on_event({"event": "run.failed", "run_id": run_id, "error": "Hermes no longer knows this run"})
                    return
                on_event({"event": "connection.lost", "run_id": run_id, "error": str(e)})
            except (OSError, ValueError) as e:
                on_event({"event": "connection.lost", "run_id": run_id, "error": str(e)})
            time.sleep(delay)
            delay = min(delay * 2, 30.0)

    def _stream(self, run_id: str, last_seq: int | None):
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "text/event-stream"}
        if last_seq is not None:
            headers["Last-Event-ID"] = str(last_seq)
        req = urllib.request.Request(f"{self.base_url}/v1/runs/{run_id}/events", headers=headers)
        try:
            resp = urllib.request.urlopen(req, timeout=120)   # keepalives arrive well within this
        except urllib.error.HTTPError as e:
            raise WorkerError(f"Hermes events: HTTP {e.code}") from e
        except (urllib.error.URLError, OSError) as e:
            raise WorkerError(f"Hermes not reachable: {e}") from e
        with resp:
            yield from parse_sse(resp)


def parse_sse(lines) -> "Iterator[dict]":
    """Parse SSE frames (bytes lines) into JSON payload dicts; comments are skipped."""
    data: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8", "replace").rstrip("\r\n") if isinstance(raw, bytes) else raw.rstrip("\r\n")
        if not line:
            if data:
                try:
                    yield json.loads("\n".join(data))
                except ValueError:
                    log.debug("Bad SSE payload: %r", data)
                data = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data.append(line[5:].lstrip())


from typing import Iterator  # noqa: E402  (used in annotations above)
