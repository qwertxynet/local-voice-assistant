from __future__ import annotations
import json, os, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .fasttools import FastTools

KEY_FILE = Path.home() / "voice-assistant/data/hermes_local_key.txt"
API_KEY = KEY_FILE.read_text().strip() if KEY_FILE.exists() else ""
TOOLS = FastTools()

class SidecarHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[sidecar-3591] {self.address_string()} - {fmt % args}", flush=True)
    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def _authed(self) -> bool:
        return (not API_KEY) or self.headers.get("Authorization", "") == f"Bearer {API_KEY}"
    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, {"ok": True, "host": "3591", "tools": sorted(m[2:] for m in dir(TOOLS) if m.startswith("t_"))})
        else:
            self._send(404, {"ok": False, "error": "not found"})
    def do_POST(self) -> None:
        if not self._authed():
            self._send(401, {"ok": False, "error": "unauthorized"})
            return
        if self.path != "/tool":
            self._send(404, {"ok": False, "error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or "{}")
            name = str(req.get("tool") or "").strip()
            args = req.get("args") or {}
            if not name:
                self._send(400, {"ok": False, "error": "missing tool"})
                return
            res = TOOLS.run(name, args)
            if isinstance(res, dict) and not req.get("include_b64"):
                res = {k: v for k, v in res.items() if k != "image_b64"}
            self._send(200, {"ok": True, "tool": name, "result": res})
        except Exception as exc:
            self._send(500, {"ok": False, "error": str(exc), "trace": traceback.format_exc(limit=3)})

def main() -> None:
    host = os.environ.get("SIDECAR_HOST", "100.76.193.66")
    port = int(os.environ.get("SIDECAR_PORT", "8767"))
    srv = ThreadingHTTPServer((host, port), SidecarHandler)
    print(f"3591 Sidecar listening on http://{host}:{port}", flush=True)
    srv.serve_forever()

if __name__ == "__main__":
    main()
