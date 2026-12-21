"""Model service: lets the voice-assistant laptop list and manage the models on this laptop's Ollama,
while Ollama itself stays bound to 127.0.0.1.

Run:  python -m voice_assistant.models.service --host <this laptop's Tailscale IP> --port 8643
It only does list / pull / import / remove / load / unload, needs the key in data/modelhost_key.txt
(created on first start; copy it to the other laptop's data folder), and should be firewalled to the
voice-assistant laptop only (scripts/modelhost-setup.ps1 does that on Windows).
"""
from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import os
import secrets
import tempfile
from pathlib import Path

from aiohttp import web

from voice_assistant.models.manager import ModelError, OllamaModels, memory_gb, valid_name

log = logging.getLogger(__name__)
MAX_IMPORT_BYTES = 200 * 2**30


def load_key(path: Path) -> str:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(32), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


def make_app(models: OllamaModels, key: str, allowed_peers: set[str] | None = None,
             hermes_log: Path | None = None, tools=None) -> web.Application:
    @web.middleware
    async def guard(request: web.Request, handler):
        peer = request.remote or ""
        if allowed_peers and peer not in allowed_peers:
            log.warning("refused %s: not an allowed address", peer)
            return web.json_response({"error": "not allowed"}, status=403)
        got = request.headers.get("Authorization", "")
        if not hmac.compare_digest(got.encode(), f"Bearer {key}".encode()):
            log.warning("refused %s: bad key", peer)
            return web.json_response({"error": "bad key"}, status=401)
        try:
            return await handler(request)
        except ModelError as e:
            return web.json_response({"error": str(e)}, status=400)

    async def run(fn, *a):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *a)

    async def streamed(request: web.Request, job) -> web.StreamResponse:
        """Run `job(progress)` in a thread, streaming its progress as JSON lines."""
        resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await resp.prepare(request)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def progress(status, fraction):
            loop.call_soon_threadsafe(q.put_nowait, {"status": status, "fraction": fraction})

        def work():
            try:
                job(progress)
                loop.call_soon_threadsafe(q.put_nowait, {"status": "success", "fraction": 1.0, "done": True})
            except Exception as e:      # noqa: BLE001 - reported to the caller
                loop.call_soon_threadsafe(q.put_nowait, {"error": str(e), "done": True})

        fut = loop.run_in_executor(None, work)
        last = None
        while True:
            ev = await q.get()
            if ev.get("done") or (ev.get("status"), round(ev.get("fraction") or 0, 2)) != last:
                await resp.write((json.dumps(ev) + "\n").encode())
                last = (ev.get("status"), round(ev.get("fraction") or 0, 2))
            if ev.get("done"):
                break
        await fut
        await resp.write_eof()
        return resp

    async def models_list(request):
        h = await run(models.info)
        return web.json_response({"models": [m.to_dict() for m in h.models], "free_ram_gb": h.free_ram_gb,
                                  "total_ram_gb": h.total_ram_gb, "free_disk_gb": h.free_disk_gb})

    async def pull(request):
        name = (await request.json()).get("name", "")
        if not valid_name(name):
            return web.json_response({"error": f"'{name}' isn't a valid model name."}, status=400)
        log.info("pull %s", name)
        return await streamed(request, lambda p: models.pull(name, p))

    async def import_model(request):
        name, filename = request.query.get("name", ""), request.query.get("filename", "model.gguf")
        if not valid_name(name):
            return web.json_response({"error": f"'{name}' isn't a valid model name."}, status=400)
        if not filename.lower().endswith(".gguf") or "/" in filename or "\\" in filename:
            return web.json_response({"error": "Only .gguf files can be imported."}, status=400)
        log.info("import %s as %s", filename, name)
        tmpdir = Path(tempfile.mkdtemp(prefix="model-import-"))
        path = tmpdir / filename
        size = 0
        with path.open("wb") as f:
            async for chunk in request.content.iter_chunked(8 << 20):
                size += len(chunk)
                if size > MAX_IMPORT_BYTES:
                    path.unlink(missing_ok=True)
                    return web.json_response({"error": "File too large."}, status=413)
                f.write(chunk)

        def job(p):
            try:
                models.import_file(path, name, p)
            finally:
                path.unlink(missing_ok=True)
                tmpdir.rmdir()
        return await streamed(request, job)

    async def remove(request):
        name = (await request.json()).get("name", "")
        log.info("remove %s", name)
        await run(models.remove, name)
        return web.json_response({"ok": True})

    async def load(request):
        body = await request.json()
        await run(models.load, body.get("name", ""), body.get("keep_alive", "5m"))
        return web.json_response({"ok": True})

    async def unload(request):
        await run(models.unload, (await request.json()).get("name", ""))
        return web.json_response({"ok": True})

    async def hermes_logs(request):
        """New lines of Hermes's agent log since byte offset `since` (read-only; that one file only)."""
        if hermes_log is None or not hermes_log.exists():
            return web.json_response({"offset": 0, "lines": [], "error": "Hermes's log isn't available here."})
        since = int(request.query.get("since", "-1"))

        def read():
            size = hermes_log.stat().st_size
            start = max(0, size - 20000) if since < 0 or since > size else since
            with open(hermes_log, "rb") as f:
                f.seek(start)
                data = f.read(min(size - start, 256_000))
            text = data.decode("utf-8", "replace")
            if start and since < 0:
                text = text.split("\n", 1)[-1]          # drop the partial first line
            cut = text.rfind("\n") + 1                  # keep a partial last line for next time
            return start + len(text[:cut].encode("utf-8")), text[:cut].splitlines()
        offset, lines = await run(read)
        return web.json_response({"offset": offset, "lines": lines[-1000:]})

    async def activity(request):
        def read():
            ps = models._call("GET", "/api/ps").get("models", [])
            free, total = memory_gb()
            return {"loaded": [{"name": m["name"], "size_gb": round(m.get("size", 0) / 2**30, 1),
                                "context": m.get("context_length", 0), "until": m.get("expires_at", "")} for m in ps],
                    "free_ram_gb": round(free, 1), "total_ram_gb": round(total, 1)}
        return web.json_response(await run(read))

    async def chat(request):
        """Direct chat with a model: {"model", "messages"} -> streamed {"delta"} lines, then {"done"}."""
        import aiohttp
        body = await request.json()
        model, msgs = str(body.get("model", "")), body.get("messages")
        if not valid_name(model) or not isinstance(msgs, list) or not msgs:
            return web.json_response({"error": "give a model and messages"}, status=400)
        resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await resp.prepare(request)
        clean_msgs = []
        for m in msgs[-60:]:
            item = {"role": str(m.get("role")), "content": str(m.get("content", ""))}
            for k in ("images", "tool_calls", "tool_name"):
                if m.get(k) is not None:
                    item[k] = m[k]
            clean_msgs.append(item)
        payload = {"model": model, "messages": clean_msgs, "stream": True}
        if body.get("think") is not None:
            payload["think"] = bool(body["think"])
        if isinstance(body.get("tools"), list):
            payload["tools"] = body["tools"]
        if isinstance(body.get("options"), dict):
            payload["options"] = body["options"]
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=900)) as s:
                async with s.post(models.base_url + "/api/chat", json=payload) as r:
                    if r.status != 200:
                        await resp.write((json.dumps({"error": (await r.text())[:300], "done": True}) + "\n").encode())
                        return resp
                    async for raw in r.content:
                        if not raw.strip():
                            continue
                        ev = json.loads(raw)
                        msg = ev.get("message") or {}
                        out = {k: v for k, v in (("delta", msg.get("content")), ("thinking", msg.get("thinking"))) if v}
                        if ev.get("done"):
                            out["done"] = True
                        if out:
                            await resp.write((json.dumps(out) + "\n").encode())
        except (ConnectionResetError, asyncio.CancelledError):
            raise
        except Exception as e:  # noqa: BLE001 - reported to the caller
            await resp.write((json.dumps({"error": str(e), "done": True}) + "\n").encode())
        await resp.write_eof()
        return resp

    async def tool(request):
        # Fast tools for the chat model on the other laptop: fixed operations with the folder rules
        # checked here, on the computer that holds the files. No shell.
        from voice_assistant.fasttools import REMOTE_NAMES
        name = request.match_info["name"]
        if tools is None or name not in REMOTE_NAMES:
            return web.json_response({"ok": False, "error": f"Unknown tool {name}."}, status=404)
        try:
            args = await request.json()
        except ValueError:
            return web.json_response({"ok": False, "error": "bad JSON"}, status=400)
        if not isinstance(args, dict):
            return web.json_response({"ok": False, "error": "arguments must be an object"}, status=400)
        out = await run(tools.run, name, args)
        log.info("tool %s %s -> %s", name, str(args.get("path") or args.get("pattern") or args.get("app") or "")[:80],
                 "ok" if out.get("ok") else out.get("error", "")[:80])
        return web.json_response(out)

    app = web.Application(middlewares=[guard], client_max_size=MAX_IMPORT_BYTES)
    app.add_routes([web.get("/models", models_list), web.post("/pull", pull), web.post("/import", import_model),
                    web.post("/remove", remove), web.post("/load", load), web.post("/unload", unload),
                    web.get("/logs/hermes", hermes_logs), web.get("/activity", activity), web.post("/chat", chat),
                    web.post("/tools/{name}", tool)])
    return app


def main() -> None:
    from voice_assistant.config import data_dir
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True, help="address to listen on (this laptop's Tailscale IP)")
    ap.add_argument("--port", type=int, default=8643)
    ap.add_argument("--allow", action="append", default=[], help="only accept this peer address (repeatable)")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    a = ap.parse_args()
    if a.host in ("0.0.0.0", "::"):
        raise SystemExit("Refusing to listen on every network; give this laptop's Tailscale IP.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    key = load_key(data_dir() / "modelhost_key.txt")
    hermes_log = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "hermes" / "logs" / "agent.log"
    from voice_assistant.fasttools import FastTools
    tools = FastTools(data_dir=data_dir(), label="the other laptop (3520)")
    app = make_app(OllamaModels(a.ollama), key, set(a.allow) or None, hermes_log=hermes_log, tools=tools)
    log.info("Model service on %s:%d (Ollama %s)", a.host, a.port, a.ollama)
    web.run_app(app, host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
