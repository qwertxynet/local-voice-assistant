"""A tiny headless-browser driver for page tests: starts an installed Chromium-family browser
(Edge, Chrome or Chromium) and talks to it over the DevTools protocol with aiohttp.
No extra packages or browser downloads. Tests skip when no such browser is installed."""
from __future__ import annotations

import asyncio
import itertools
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.request import urlopen

CANDIDATES = [
    os.environ.get("VA_TEST_BROWSER", ""),
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "chromium", "chromium-browser", "google-chrome", "microsoft-edge",
]


def find_browser() -> str | None:
    for c in CANDIDATES:
        if not c:
            continue
        p = c if Path(c).is_file() else shutil.which(c)
        if p:
            return p
    return None


class Browser:
    def __init__(self, exe: str):
        self.dir = tempfile.mkdtemp(prefix="va-headless-")
        self.proc = subprocess.Popen(
            [exe, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self.dir}",
             "--no-first-run", "--no-default-browser-check", "--disable-gpu", "--disable-extensions",
             "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        port_file = Path(self.dir) / "DevToolsActivePort"
        t = time.time()
        while not port_file.exists() or not port_file.read_text().strip():
            if time.time() - t > 20 or self.proc.poll() is not None:
                raise RuntimeError("headless browser didn't start")
            time.sleep(0.1)
        port = int(port_file.read_text().split()[0])
        t = time.time()
        while True:
            targets = json.load(urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5))
            pages = [x for x in targets if x.get("type") == "page"]
            if pages or time.time() - t > 10:
                break
            time.sleep(0.2)
        self.ws_url = pages[0]["webSocketDebuggerUrl"]
        self.events: list[dict] = []
        self._ids = itertools.count(1)
        self._wait: dict[int, asyncio.Future] = {}
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self._run(self._connect())

    def _run(self, coro, timeout=20):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    async def _connect(self):
        import aiohttp
        self.session = aiohttp.ClientSession()
        self.ws = await self.session.ws_connect(self.ws_url, max_msg_size=0)
        self.loop.create_task(self._reader())

    async def _reader(self):
        async for m in self.ws:
            data = json.loads(m.data)
            if "id" in data and data["id"] in self._wait:
                self._wait.pop(data["id"]).set_result(data)
            else:
                self.events.append(data)

    async def _call(self, method, params):
        i = next(self._ids)
        fut = self.loop.create_future()
        self._wait[i] = fut
        await self.ws.send_str(json.dumps({"id": i, "method": method, "params": params or {}}))
        return await asyncio.wait_for(fut, 15)

    def call(self, method: str, params: dict | None = None) -> dict:
        res = self._run(self._call(method, params))
        if "error" in res:
            raise RuntimeError(f"{method}: {res['error']}")
        return res.get("result", {})

    def js(self, expr: str):
        """Evaluate in the page and return the value (awaits promises)."""
        r = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"].get("exception", {}).get("description") or r["exceptionDetails"])
        return r["result"].get("value")

    def wait_js(self, expr: str, timeout: float = 10):
        t = time.time()
        while time.time() - t < timeout:
            v = self.js(expr)
            if v:
                return v
            time.sleep(0.1)
        raise AssertionError(f"timed out waiting for: {expr} (page errors: {self.errors()})")

    def errors(self) -> list[str]:
        """Uncaught script errors on the page so far."""
        out = []
        for e in self.events:
            if e.get("method") == "Runtime.exceptionThrown":
                d = e["params"]["exceptionDetails"]
                out.append((d.get("exception") or {}).get("description") or d.get("text", ""))
        return out

    def close(self):
        try:
            self._run(self.ws.close(), 5)
            self._run(self.session.close(), 5)
        except Exception:  # noqa: BLE001
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.dir, ignore_errors=True)
