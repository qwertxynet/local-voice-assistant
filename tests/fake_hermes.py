"""Mimics Hermes Agent's /v1/runs HTTP API (wire format from Hermes v1.0.5's
gateway/platforms/api_server_runs.py): SSE frames "id: <seq>\\ndata: <json>\\n\\n",
": open" / ": keepalive" comments, Bearer auth."""
from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeHermes:
    def __init__(self, key="k" * 32, script=None, step_delay=0.02, authority=True):
        """``script(run)`` yields event dicts (without run_id/seq); ``run`` has .stop_requested,
        .steers, .approvals, .input, .instructions."""
        self.key = key
        self.script = script or (lambda run: iter([{"event": "run.completed", "completed": True}]))
        self.step_delay = step_delay
        self.runs: dict[str, "Run"] = {}
        self.drop_stream_after: int | None = None   # simulate a dropped SSE connection once
        self.authority = authority                  # v1.0.5 default: strict {request_id, execution_generation, choice}
        fake = self

        class Run:
            def __init__(self, body):
                self.id = "run_" + uuid.uuid4().hex[:8]
                self.input, self.instructions = body.get("input"), body.get("instructions")
                self.body = body
                self.events: list[dict] = []
                self.done = False
                self.stop_requested = False
                self.steers: list[str] = []
                self.approvals: list[dict] = []
                self.pending: dict | None = None
                self.cv = threading.Condition()
                threading.Thread(target=self._play, daemon=True).start()

            def _play(self):
                for ev in fake.script(self):
                    time.sleep(fake.step_delay)
                    if ev["event"] == "approval.request":
                        self.pending = {"prompt_id": ev.get("prompt_id") or "prompt_1", "kind": "approval"}
                    with self.cv:
                        self.events.append({**ev, "run_id": self.id, "timestamp": time.time(), "seq": len(self.events)})
                        if ev["event"] in ("run.completed", "run.failed", "run.cancelled", "run.interrupted"):
                            self.done = True
                        self.cv.notify_all()
                with self.cv:
                    self.done = True
                    self.cv.notify_all()

        self.Run = Run

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _auth(self):
                if self.headers.get("Authorization") != f"Bearer {fake.key}":
                    self._json({"error": {"message": "Invalid API key"}}, 401)
                    return False
                return True

            def _json(self, obj, code=200):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n)) if n else {}

            def do_GET(self):
                if self.path == "/health":
                    return self._json({"status": "ok"})
                if not self._auth():
                    return
                if self.path == "/v1/models":
                    return self._json({"object": "list", "data": [{"id": "hermes-agent"}]})
                parts = self.path.split("/")
                run = fake.runs.get(parts[3]) if len(parts) > 3 else None
                if run is None:
                    return self._json({"error": {"message": "not found"}}, 404)
                if len(parts) == 4:
                    st = {"run_id": run.id, "status": "completed" if run.done else "running"}
                    if fake.authority:
                        st.update(execution_generation=1, pending_controls=[run.pending] if run.pending else [])
                    return self._json(st)
                last = self.headers.get("Last-Event-ID")
                start = int(last) + 1 if last is not None else 0
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b": open\n\n")
                sent = 0
                i = start
                try:
                    while True:
                        with run.cv:
                            while i >= len(run.events) and not run.done:
                                run.cv.wait(0.5)
                            batch = run.events[i:]
                            finished = run.done and i + len(batch) >= len(run.events)
                        for ev in batch:
                            self.wfile.write(f"id: {ev['seq']}\ndata: {json.dumps(ev)}\n\n".encode())
                            self.wfile.flush()
                            i += 1
                            sent += 1
                            if fake.drop_stream_after is not None and sent >= fake.drop_stream_after:
                                fake.drop_stream_after = None
                                return               # connection drops mid-run
                        if finished:
                            self.wfile.write(b": stream closed\n\n")
                            return
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return

            def do_POST(self):
                body = self._body()          # read first: answering early can reset the connection
                if not self._auth():
                    return
                if self.path == "/v1/runs":
                    run = fake.Run(body)
                    fake.runs[run.id] = run
                    return self._json({"object": "hermes.run", "run_id": run.id, "status": "started"}, 202)
                parts = self.path.split("/")
                run = fake.runs.get(parts[3])
                if run is None:
                    return self._json({"error": {"message": "not found"}}, 404)
                action = parts[4]
                if action == "stop":
                    run.stop_requested = True
                    return self._json({"run_id": run.id, "status": "stopping"})
                if action == "steer":
                    run.steers.append(body.get("input"))
                    return self._json({"run_id": run.id, "status": "queued"})
                if action == "approval":
                    if fake.authority:          # mirrors api_server_authority_runs.respond_run
                        if set(body) != {"request_id", "execution_generation", "choice"}:
                            return self._json({"error": {"message": "invalid_params"}}, 400)
                        if run.pending is None or body["request_id"] != run.pending["prompt_id"] \
                                or body["execution_generation"] != 1:
                            return self._json({"error": {"message": "approval_not_pending"}}, 409)
                    run.pending = None
                    run.approvals.append(body)
                    return self._json({"object": "hermes.run.approval_response", "run_id": run.id,
                                       "choice": body.get("choice"), "resolved": 1})
                self._json({"error": "unknown"}, 404)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
