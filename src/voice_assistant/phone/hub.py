"""The phone app's server: serves the page, pairs phones, and carries one WebSocket per phone.

Security (docs/NETWORK.md has the whole picture):
- The server listens on 127.0.0.1 only. `tailscale serve` on this laptop is the only way in
  from outside: HTTPS, and only for devices on your own tailnet.
- Every request must carry the Tailscale identity header that `tailscale serve` adds, for the
  allowed account (by default this computer's own Tailscale account).
- The WebSocket needs a paired phone's token as its first message, and a same-origin Origin.
- Pairing needs a 6-digit code shown on the laptop (5 minutes, once, 5 tries).

The hub runs its own asyncio loop in a thread. Methods called from other threads (emit,
send_audio, send_flush, revoke) hand their work to that loop.
"""
from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import secrets
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from .pairing import PairingBook

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent / "web"
ID_HEADER = "Tailscale-User-Login"
AUTH_TIMEOUT_S = 5.0
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("text/javascript", ".js")


def tailscale_info() -> dict:
    """This computer's Tailscale account login and its HTTPS name (e.g. laptop.tailnet.ts.net)."""
    exe = shutil.which("tailscale") or (r"C:\Program Files\Tailscale\tailscale.exe"
                                        if Path(r"C:\Program Files\Tailscale\tailscale.exe").exists() else None)
    if not exe:
        return {}
    try:
        out = subprocess.run([exe, "status", "--json"], capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        d = json.loads(out.stdout)
        uid = str(d["Self"]["UserID"])
        return {"login": d["User"][uid]["LoginName"], "dns": d["Self"].get("DNSName", "").rstrip("."),
                "https": bool(d.get("CertDomains"))}
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return {}


def tailscale_owner() -> str | None:
    return tailscale_info().get("login")


@dataclass
class Client:
    id: str
    device_id: str
    name: str
    ws: object = field(repr=False)


class PhoneHub:
    def __init__(self, book: PairingBook, port: int = 8765, require_tailscale: bool = True,
                 allowed_login: str = "", on_command: Callable[[str, dict], None] = lambda cid, m: None,
                 on_audio: Callable[[str, bytes], None] = lambda cid, b: None,
                 snapshot: Callable[[], dict] = dict, on_clients: Callable[[], None] = lambda: None,
                 on_photo: Callable[[str, bytes, str, str], None] = lambda dev_id, data, mime, caption: None,
                 owner_lookup: Callable[[], str | None] = tailscale_owner, host: str = "127.0.0.1"):
        self.book = book
        self.port = port
        self.host = host
        self.require_tailscale = require_tailscale
        self._allowed = allowed_login.strip().lower()
        self._owner_lookup = owner_lookup
        self.on_command = on_command
        self.on_audio = on_audio
        self.snapshot = snapshot
        self.on_clients = on_clients
        self.on_photo = on_photo
        self.clients: dict[str, Client] = {}
        self.active: str | None = None          # the client whose mic/speaker is in use
        self.error: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._runner = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()

    # -- lifecycle -------------------------------------------------------------------
    def start(self) -> bool:
        self._thread = threading.Thread(target=self._run, name="phone-hub", daemon=True)
        self._thread.start()
        self._ready.wait(10)
        return self.error is None

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except Exception as e:  # noqa: BLE001  (port in use, aiohttp missing...)
            self.error = f"Phone server couldn't start: {e}"
            log.exception("phone hub failed")
            self._ready.set()
            return
        self._ready.set()
        self._loop.create_task(self._keepalive())
        self._loop.run_forever()

    async def _keepalive(self) -> None:
        """A small message every 15 s, so the page can tell a live connection from a dead one
        (a phone can keep a socket that silently stopped working)."""
        while True:
            await asyncio.sleep(15)
            for c in list(self.clients.values()):
                try:
                    await c.ws.send_str('{"type":"ping"}')
                except Exception:  # noqa: BLE001
                    pass

    async def _serve(self) -> None:
        from aiohttp import web

        app = web.Application(middlewares=[web.middleware(lambda request, handler: self._identity(request, handler))], client_max_size=12 * 1024 * 1024)
        app.router.add_get("/ws", self._ws)
        app.router.add_post("/api/pair", self._pair)
        app.router.add_post("/api/photo", self._photo)
        app.router.add_post("/api/client-error", self._client_error)
        app.router.add_get("/", self._static)
        app.router.add_get("/{name}", self._static)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]   # real port when 0 was asked
        log.info("Phone server on %s:%d", self.host, self.port)

    def close(self) -> None:
        if not self._loop:
            return

        async def shutdown():
            for c in list(self.clients.values()):
                await c.ws.close()
            if self._runner:
                await self._runner.cleanup()
        try:
            asyncio.run_coroutine_threadsafe(shutdown(), self._loop).result(5)
        except Exception:  # noqa: BLE001
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(3)

    # -- who may connect -------------------------------------------------------------
    def allowed_login(self) -> str | None:
        if not self._allowed:
            owner = self._owner_lookup()
            if owner:
                self._allowed = owner.lower()
        return self._allowed or None

    def _identity_ok(self, request) -> tuple[bool, str]:
        if not self.require_tailscale:
            return True, request.headers.get(ID_HEADER, "")
        login = request.headers.get(ID_HEADER, "").strip().lower()
        if not login:
            return False, "This page only opens through Tailscale (no Tailscale identity on the request)."
        allowed = self.allowed_login()
        if allowed is None:
            return False, "The laptop can't tell which Tailscale account is allowed (set phone.allowed_login)."
        if login != allowed:
            return False, "This Tailscale account isn't allowed."
        return True, login

    async def _identity(self, request, handler):
        from aiohttp import web

        ok, why = self._identity_ok(request)
        if not ok:
            log.warning("phone request refused: %s", why)
            return web.Response(status=403, text=why)
        request["login"] = why
        resp = await handler(request)
        if request.path in ("/", "/ws", "/pair"):
            log.info("phone request: %s %s -> %s", request.method, request.path, getattr(resp, "status", "?"))
        return resp

    # -- HTTP --------------------------------------------------------------------------
    async def _static(self, request):
        from aiohttp import web

        name = request.match_info.get("name") or "index.html"
        path = (WEB_DIR / name).resolve()
        if path.parent != WEB_DIR or not path.is_file():
            raise web.HTTPNotFound()
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        headers = {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff",
                   "Referrer-Policy": "no-referrer"}
        if name == "index.html":
            headers["Content-Security-Policy"] = ("default-src 'self'; connect-src 'self'; img-src 'self' data: blob:; "
                                                  "style-src 'self'; script-src 'self'; media-src 'self' blob:")
        return web.Response(body=path.read_bytes(), content_type=ctype.split(";")[0], headers=headers)

    async def _client_error(self, request):
        """The phone page reports its own script errors here, so they show in the laptop's log."""
        from aiohttp import web

        raw = (await request.content.read(4000)).decode("utf-8", "replace")
        text = " ".join(raw.split())[:1500]
        (log.info if text.startswith(("page started:", "ws ")) else log.warning)("phone page: %s", text)
        return web.Response(status=204)

    async def _pair(self, request):
        from aiohttp import web

        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            body = {}
        token, msg = self.book.pair(str(body.get("code", "")), str(body.get("name", "")), request["login"])
        return web.json_response({"ok": token is not None, "token": token, "message": msg},
                                 status=200 if token else 403)

    async def _photo(self, request):
        from aiohttp import web

        token = request.headers.get("X-Phone-Token", "").strip()
        dev = self.book.check(token)
        if dev is None:
            return web.json_response({"ok": False, "message": "This phone isn't paired (or was removed)."}, status=401)
        ctype = request.content_type or ""
        if not ctype.startswith("multipart/"):
            return web.json_response({"ok": False, "message": "Expected multipart photo upload."}, status=400)
        max_bytes = 10 * 1024 * 1024
        data = bytearray()
        mime = ""
        caption = ""
        try:
            reader = await request.multipart()
            while (part := await reader.next()) is not None:
                if part.name == "photo":
                    mime = (part.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                    while True:
                        chunk = await part.read_chunk(64 * 1024)
                        if not chunk:
                            break
                        data.extend(chunk)
                        if len(data) > max_bytes:
                            return web.json_response({"ok": False, "message": "Photo exceeds 10 MB limit."}, status=413)
                elif part.name == "caption":
                    caption = (await part.read(decode=True))[:2000].decode("utf-8", "replace").strip()[:1000]
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "message": f"Invalid photo upload: {exc}"}, status=400)
        raw = bytes(data)
        if not raw:
            return web.json_response({"ok": False, "message": "No photo data received."}, status=400)
        if raw.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
            mime = "image/webp"
        elif mime not in ("image/jpeg", "image/png", "image/webp"):
            return web.json_response({"ok": False, "message": "Unsupported image format (use JPEG, PNG, or WebP)."}, status=400)
        caption = caption or "What is in this photo?"
        self.on_photo(dev.id, raw, mime, caption)
        log.info("phone photo received from %s: %d bytes (%s)", dev.name, len(raw), mime)
        return web.json_response({"ok": True, "bytes": len(raw)})

    # -- WebSocket ---------------------------------------------------------------------
    def _origin_ok(self, request) -> bool:
        origin = request.headers.get("Origin")
        if not origin:
            return False
        return urlparse(origin).netloc == request.headers.get("Host", "")

    async def _ws(self, request):
        from aiohttp import WSMsgType, web

        if not self._origin_ok(request):
            log.warning("phone socket refused: origin %r vs host %r", request.headers.get("Origin"),
                        request.headers.get("Host"))
            return web.Response(status=403, text="Bad origin.")
        t0 = time.monotonic()
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1024 * 1024)
        await ws.prepare(request)
        try:
            first = await ws.receive(timeout=AUTH_TIMEOUT_S)
            msg = json.loads(first.data) if first.type == WSMsgType.TEXT else {}
        except Exception:  # noqa: BLE001
            msg = {}
        dev = self.book.check(str(msg.get("token", ""))) if msg.get("type") == "auth" else None
        if dev is None:
            log.warning("phone socket refused: %s", "bad token" if msg.get("type") == "auth" else "no auth message in time")
            try:
                await ws.send_json({"type": "auth", "ok": False, "message": "This phone isn't paired (or was removed)."})
                await ws.close(code=4401)
            except Exception:  # noqa: BLE001 - the page already left (e.g. reloaded mid-connect)
                pass
            return ws
        self.book.touch_save()
        client = Client(id=secrets.token_hex(4), device_id=dev.id, name=dev.name, ws=ws)
        self.clients[client.id] = client
        log.info("phone connected: %s (client %s)", dev.name, client.id)
        await ws.send_json({"type": "auth", "ok": True, "name": dev.name, "client": client.id})
        try:
            await ws.send_json({"type": "hello", **self.snapshot()})
        except Exception:  # noqa: BLE001
            log.exception("phone snapshot failed")
        self._changed()
        try:
            async for m in ws:
                if m.type == WSMsgType.BINARY:
                    if client.id == self.active:
                        self.on_audio(client.id, m.data)
                elif m.type == WSMsgType.TEXT:
                    try:
                        cmd = json.loads(m.data)
                    except ValueError:
                        continue
                    if isinstance(cmd, dict) and isinstance(cmd.get("type"), str):
                        if cmd["type"] in ("listen", "text"):
                            self.active = client.id
                        self.on_command(client.id, cmd)
        finally:
            log.info("phone disconnected: %s after %.0f s (close code %s, %s)", dev.name, time.monotonic() - t0,
                     ws.close_code, ws.exception() or "no error")
            self.clients.pop(client.id, None)
            self._changed()
            self.on_command(client.id, {"type": "gone"})
            if self.active == client.id:
                self.active = None
        return ws

    def _changed(self) -> None:
        try:
            self.on_clients()
        except Exception:  # noqa: BLE001
            log.exception("on_clients failed")

    # -- sending (any thread) -----------------------------------------------------------
    def _submit(self, coro_fn) -> None:
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(lambda: asyncio.ensure_future(coro_fn()))

    def reply(self, cid: str, event: dict) -> None:
        async def go():
            client = self.clients.get(cid)
            if client is not None:
                try:
                    await client.ws.send_str(json.dumps(event))
                except (ConnectionError, RuntimeError):
                    pass
        self._submit(go)

    def emit(self, event: dict) -> None:
        data = json.dumps(event)

        async def go():
            for c in list(self.clients.values()):
                try:
                    await c.ws.send_str(data)
                except Exception:  # noqa: BLE001
                    pass
        self._submit(go)

    def send_audio(self, data: bytes) -> None:
        c = self.clients.get(self.active or "")
        if c is None:
            return

        async def go():
            try:
                await c.ws.send_bytes(data)
            except Exception:  # noqa: BLE001
                pass
        self._submit(go)

    def send_flush(self) -> None:
        c = self.clients.get(self.active or "")
        if c is not None:
            async def go():
                try:
                    await c.ws.send_str('{"type":"flush"}')
                except Exception:  # noqa: BLE001
                    pass
            self._submit(go)

    def revoke(self, device_id: str) -> bool:
        ok = self.book.revoke(device_id)

        async def go():
            for c in [c for c in self.clients.values() if c.device_id == device_id]:
                await c.ws.send_json({"type": "auth", "ok": False, "message": "This phone was removed on the laptop."})
                await c.ws.close(code=4401)
        self._submit(go)
        return ok

    def connected_names(self) -> list[str]:
        return [c.name for c in self.clients.values()]
