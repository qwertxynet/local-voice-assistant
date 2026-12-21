"""A tiny HTTP server that mimics Ollama's streaming /api/chat for tests."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOllama:
    def __init__(self, reply="Hello there, friend.", token_delay=0.01, models=("qwen-test:2b",)):
        self.reply = reply
        self.token_delay = token_delay
        self.models = list(models)
        self.requests: list[dict] = []
        self.disconnects = 0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._json({"models": [{"name": m} for m in fake.models]})
                elif self.path == "/api/version":
                    self._json({"version": "0.0-fake"})
                elif self.path == "/api/ps":
                    self._json({"models": []})
                else:
                    self._json({"error": "not found"}, 404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                if body.get("model") not in fake.models:
                    self._json({"error": f"model '{body.get('model')}' not found"}, 404)
                    return
                if not body.get("messages"):
                    self._json({"done": True})  # preload
                    return
                reply = fake.reply(body) if callable(fake.reply) else fake.reply
                if isinstance(reply, dict) and reply.get("http_error"):
                    self._json({"error": reply.get("error", "error")}, reply["http_error"])
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                if isinstance(reply, dict):        # {"tool_calls": [...], "content": "..."}
                    msg = {"model": body["model"], "message": {"role": "assistant", "content": reply.get("content", ""),
                           "tool_calls": reply["tool_calls"]}, "done": False}
                    end = {"model": body["model"], "message": {"role": "assistant", "content": ""}, "done": True,
                           "done_reason": "stop", "eval_count": 5, "eval_duration": 1000000, "prompt_eval_count": 42}
                    self.wfile.write((json.dumps(msg) + "\n" + json.dumps(end) + "\n").encode())
                    self.wfile.flush()
                    return
                words = reply.split(" ")
                t0 = time.perf_counter()
                try:
                    for i, w in enumerate(words):
                        chunk = w if i == 0 else " " + w
                        msg = {"model": body["model"], "message": {"role": "assistant", "content": chunk}, "done": False}
                        self.wfile.write((json.dumps(msg) + "\n").encode())
                        self.wfile.flush()
                        time.sleep(fake.token_delay)
                    dur = time.perf_counter() - t0
                    end = {"model": body["model"], "message": {"role": "assistant", "content": ""}, "done": True,
                           "done_reason": "stop", "eval_count": len(words), "eval_duration": int(dur * 1e9),
                           "prompt_eval_count": 42, "load_duration": 1000}
                    self.wfile.write((json.dumps(end) + "\n").encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    fake.disconnects += 1

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
