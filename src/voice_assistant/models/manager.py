"""Manage the models in an Ollama install: list, download, import a .gguf file, remove, load, unload.

`OllamaModels` talks to a local Ollama (documented endpoints only: /api/tags, /api/ps, /api/pull,
/api/blobs/:digest, /api/create, /api/delete, /api/generate). `RemoteModels` has the same methods and
talks to the model service (`voice_assistant.models.service`) on the other laptop, whose Ollama stays
private to that laptop. The app uses either through the same interface.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol

Progress = Callable[[str, float | None], None]     # (status text, fraction 0..1 or None)


class ModelError(RuntimeError):
    pass


HERMES_MIN_CTX = 16384


@dataclass
class ModelInfo:
    name: str
    size_gb: float
    loaded: bool = False
    pinned: bool = False         # kept loaded indefinitely (keep_alive -1)
    family: str = ""
    params: str = ""             # e.g. "35.0B"
    quant: str = ""
    ctx: int = 0                 # context window set in the model (num_ctx); 0 = Ollama's default (4,096)

    @property
    def hermes_ready(self) -> bool:
        """Hermes's instructions alone are ~8,000 tokens: a model left at Ollama's default 4,096-token
        window gets them cut off (seen live: Hermes wrote one note and stopped)."""
        return self.ctx >= HERMES_MIN_CTX

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HostInfo:
    models: list[ModelInfo]
    free_ram_gb: float
    total_ram_gb: float
    free_disk_gb: float


class ModelSource(Protocol):
    label: str
    def info(self) -> HostInfo: ...
    def pull(self, name: str, progress: Progress | None = None) -> None: ...
    def import_file(self, path: Path, name: str, progress: Progress | None = None) -> None: ...
    def remove(self, name: str) -> None: ...
    def load(self, name: str, keep_alive: str | int = "5m") -> None: ...
    def unload(self, name: str) -> None: ...


def valid_name(name: str) -> bool:
    import re
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._\-/]{0,120}(:[A-Za-z0-9._\-]{1,60})?", name or ""))


def memory_gb() -> tuple[float, float]:
    """(free, total) physical memory in GB, without extra dependencies."""
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        return vm.available / 2**30, vm.total / 2**30
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MS(); ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return ms.ullAvailPhys / 2**30, ms.ullTotalPhys / 2**30
    try:
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
        kb = lambda k: float(info[k].strip().split()[0])
        return kb("MemAvailable") / 2**20, kb("MemTotal") / 2**20
    except (OSError, KeyError, ValueError):
        return 0.0, 0.0


def ollama_models_dir() -> Path:
    if os.environ.get("OLLAMA_MODELS"):
        return Path(os.environ["OLLAMA_MODELS"])
    return Path.home() / ".ollama" / "models"


class OllamaModels:
    """Models in a local Ollama."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", label: str = "this laptop"):
        self.base_url = base_url.rstrip("/")
        self.label = label

    # -- HTTP -----------------------------------------------------------------
    def _call(self, method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as e:
            raise ModelError(_ollama_error(e)) from e
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ModelError(f"Ollama isn't reachable on {self.label}: {e}") from e

    def _stream(self, path: str, body: dict, progress: Progress | None, timeout: float = 3600.0) -> None:
        req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for line in r:
                    if not line.strip():
                        continue
                    ev = json.loads(line)
                    if ev.get("error"):
                        raise ModelError(ev["error"])
                    total, done = ev.get("total"), ev.get("completed")
                    if progress:
                        progress(ev.get("status", ""), (done / total) if total and done is not None else None)
        except urllib.error.HTTPError as e:
            raise ModelError(_ollama_error(e)) from e
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ModelError(f"Ollama isn't reachable on {self.label}: {e}") from e

    # -- operations -------------------------------------------------------------
    def info(self) -> HostInfo:
        tags = self._call("GET", "/api/tags").get("models", [])
        running = {m["name"]: m for m in self._call("GET", "/api/ps").get("models", [])}
        models = []
        for m in sorted(tags, key=lambda m: m["name"]):
            d = m.get("details") or {}
            run = running.get(m["name"])
            models.append(ModelInfo(
                name=m["name"], size_gb=round(m.get("size", 0) / 2**30, 1), loaded=run is not None,
                pinned=bool(run and str(run.get("expires_at", "")).startswith(("22", "23", "24", "25"))),
                family=d.get("family", ""), params=d.get("parameter_size", ""), quant=d.get("quantization_level", ""),
                ctx=self._ctx(m["name"])))
        free, total = memory_gb()
        try:
            disk = shutil.disk_usage(ollama_models_dir() if ollama_models_dir().exists() else Path.home()).free / 2**30
        except OSError:
            disk = 0.0
        return HostInfo(models, round(free, 1), round(total, 1), round(disk, 1))

    def activity(self) -> dict:
        ps = self._call("GET", "/api/ps").get("models", [])
        free, total = memory_gb()
        return {"loaded": [{"name": m["name"], "size_gb": round(m.get("size", 0) / 2**30, 1),
                            "context": m.get("context_length", 0), "until": m.get("expires_at", "")} for m in ps],
                "free_ram_gb": round(free, 1), "total_ram_gb": round(total, 1)}

    def _ctx(self, name: str) -> int:
        try:
            params = self._call("POST", "/api/show", {"model": name}).get("parameters") or ""
        except Exception:  # noqa: BLE001 - only used for a warning
            return 0
        import re
        m = re.search(r"^\s*num_ctx\s+(\d+)", params, re.M)
        return int(m.group(1)) if m else 0

    def pull(self, name: str, progress: Progress | None = None) -> None:
        if not valid_name(name):
            raise ModelError(f"'{name}' isn't a valid model name (e.g. qwen3:8b).")
        self._stream("/api/pull", {"model": name, "stream": True}, progress)

    def import_file(self, path: Path, name: str, progress: Progress | None = None) -> None:
        """Import a .gguf model file under `name` (uploads it to Ollama as a blob, then creates the model)."""
        path = Path(path)
        if not valid_name(name):
            raise ModelError(f"'{name}' isn't a valid model name.")
        if path.suffix.lower() != ".gguf" or not path.is_file():
            raise ModelError("Pick a .gguf model file.")
        size = path.stat().st_size
        h = hashlib.sha256()
        with path.open("rb") as f:
            done = 0
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk); done += len(chunk)
                if progress:
                    progress("checking the file", done / size * 0.3)
        digest = "sha256:" + h.hexdigest()
        self._upload_blob(path, digest, size, progress)
        self._stream("/api/create", {"model": name, "files": {path.name: digest}, "stream": True},
                     (lambda s, f: progress(s, 0.95)) if progress else None)
        if progress:
            progress("success", 1.0)

    def _upload_blob(self, path: Path, digest: str, size: int, progress: Progress | None) -> None:
        import http.client
        from urllib.parse import urlsplit
        u = urlsplit(self.base_url)
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
        try:
            conn.request("HEAD", f"/api/blobs/{digest}")
            r = conn.getresponse(); r.read()
            if r.status == 200:
                return                                   # Ollama already has it
            conn.putrequest("POST", f"/api/blobs/{digest}")
            conn.putheader("Content-Length", str(size))
            conn.endheaders()
            sent = 0
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    conn.send(chunk); sent += len(chunk)
                    if progress:
                        progress("copying into Ollama", 0.3 + sent / size * 0.6)
            r = conn.getresponse(); body = r.read()
            if r.status not in (200, 201):
                raise ModelError(f"Ollama refused the file: {body.decode(errors='replace')[:200]}")
        except OSError as e:
            raise ModelError(f"Ollama isn't reachable on {self.label}: {e}") from e
        finally:
            conn.close()

    def remove(self, name: str) -> None:
        self._call("DELETE", "/api/delete", {"model": name})

    def load(self, name: str, keep_alive: str | int = "5m") -> None:
        self._call("POST", "/api/generate", {"model": name, "keep_alive": keep_alive}, timeout=900)

    def unload(self, name: str) -> None:
        self._call("POST", "/api/generate", {"model": name, "keep_alive": 0}, timeout=120)


def _ollama_error(e: urllib.error.HTTPError) -> str:
    try:
        return json.loads(e.read().decode("utf-8")).get("error") or f"HTTP {e.code}"
    except Exception:
        return f"HTTP {e.code}"


class RemoteModels:
    """The same operations on the other laptop, through its model service."""

    def __init__(self, base_url: str, key: str, label: str = "the worker laptop"):
        self.advisor_bridge = False
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.label = label

    def _req(self, method: str, path: str, body: dict | None = None, timeout: float = 30.0):
        data = json.dumps(body).encode() if body is not None else None
        return urllib.request.Request(self.base_url + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})

    def _call(self, method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> dict:
        try:
            with urllib.request.urlopen(self._req(method, path, body), timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as e:
            raise ModelError(_service_error(e)) from e
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ModelError(f"The model service on {self.label} isn't reachable: {e}") from e

    def crew_command(self, tid, action, text):
        if not self.advisor_bridge:
            raise ModelError("IRC bridge unavailable")
        client = RemoteModels("http://127.0.0.1:18644", self.key)
        return client._call("POST", "/activity", {"task": tid, "action": action, "text": text}, timeout=4)

    def crew_activity(self):
        if not self.advisor_bridge:
            return []
        client = RemoteModels("http://127.0.0.1:18644", self.key)
        return client._call("GET", "/activity", timeout=3).get("entries", [])

    def advise(self, objective: str, *, direct: bool = False) -> dict:
        from ..fasttools import redact
        if len(objective) > 3000:
            return {"status": "Objective exceeds 3000 characters"}
        server = RemoteModels("http://127.0.0.1:18644", self.key) if self.advisor_bridge else self
        return server._call("POST", "/advisor", {"objective": redact(objective), "direct": direct}, timeout=75)

    def _stream(self, path: str, body: dict, progress: Progress | None, data: bytes | None = None) -> None:
        try:
            with urllib.request.urlopen(self._req("POST", path, body), timeout=7200) as r:
                for line in r:
                    if not line.strip():
                        continue
                    ev = json.loads(line)
                    if ev.get("error"):
                        raise ModelError(ev["error"])
                    if progress:
                        progress(ev.get("status", ""), ev.get("fraction"))
        except urllib.error.HTTPError as e:
            raise ModelError(_service_error(e)) from e
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ModelError(f"The model service on {self.label} isn't reachable: {e}") from e

    def hermes_logs(self, since: int = -1) -> tuple[int, list[str]]:
        d = self._call("GET", f"/logs/hermes?since={int(since)}", timeout=15)
        if d.get("error"):
            raise ModelError(d["error"])
        return int(d.get("offset", 0)), list(d.get("lines", []))

    def activity(self) -> dict:
        return self._call("GET", "/activity", timeout=15)

    def tool(self, name: str, args: dict, timeout: float = 30.0) -> dict:
        """Run a fast tool on the worker laptop (see fasttools.py)."""
        return self._call("POST", f"/tools/{name}", args, timeout=timeout)

    def chat(self, model: str, messages: list[dict], on_delta, cancel=lambda: False, think: bool | None = None) -> str:
        """Direct chat with `model` on the worker laptop; calls on_delta(text) as it streams. Returns the reply."""
        body = {"model": model, "messages": messages}
        if think is not None:
            body["think"] = think
        out = []
        try:
            with urllib.request.urlopen(self._req("POST", "/chat", body), timeout=900) as r:
                for line in r:
                    if cancel():
                        break
                    if not line.strip():
                        continue
                    ev = json.loads(line)
                    if ev.get("error"):
                        raise ModelError(ev["error"])
                    if ev.get("delta"):
                        out.append(ev["delta"])
                        on_delta(ev["delta"])
                    if ev.get("done"):
                        break
        except urllib.error.HTTPError as e:
            raise ModelError(_service_error(e)) from e
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ModelError(f"The model service on {self.label} isn't reachable: {e}") from e
        return "".join(out)

    def info(self) -> HostInfo:
        d = self._call("GET", "/models")
        fields = set(ModelInfo.__dataclass_fields__)
        return HostInfo([ModelInfo(**{k: v for k, v in m.items() if k in fields}) for m in d["models"]], d["free_ram_gb"], d["total_ram_gb"], d["free_disk_gb"])

    def pull(self, name: str, progress: Progress | None = None) -> None:
        self._stream("/pull", {"name": name}, progress)

    def import_file(self, path: Path, name: str, progress: Progress | None = None) -> None:
        """Streams the file to the service, which imports it into its Ollama."""
        import http.client
        from urllib.parse import quote, urlsplit
        path = Path(path)
        if path.suffix.lower() != ".gguf" or not path.is_file():
            raise ModelError("Pick a .gguf model file.")
        u = urlsplit(self.base_url)
        size = path.stat().st_size
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=7200)
        try:
            conn.putrequest("POST", f"/import?name={quote(name)}&filename={quote(path.name)}")
            conn.putheader("Authorization", f"Bearer {self.key}")
            conn.putheader("Content-Length", str(size))
            conn.putheader("Content-Type", "application/octet-stream")
            conn.endheaders()
            sent = 0
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    conn.send(chunk); sent += len(chunk)
                    if progress:
                        progress(f"sending to {self.label}", sent / size * 0.5)
            r = conn.getresponse()
            if r.status != 200:
                raise ModelError(f"{self.label} refused the file: {r.read().decode(errors='replace')[:200]}")
            buf = b""
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        ev = json.loads(line)
                        if ev.get("error"):
                            raise ModelError(ev["error"])
                        if progress:
                            f = ev.get("fraction")
                            progress(ev.get("status", ""), 0.5 + f * 0.5 if f is not None else None)
        except OSError as e:
            raise ModelError(f"The model service on {self.label} isn't reachable: {e}") from e
        finally:
            conn.close()

    def remove(self, name: str) -> None:
        self._call("POST", "/remove", {"name": name})

    def load(self, name: str, keep_alive: str | int = "5m") -> None:
        self._call("POST", "/load", {"name": name, "keep_alive": keep_alive}, timeout=900)

    def unload(self, name: str) -> None:
        self._call("POST", "/unload", {"name": name}, timeout=120)


def _service_error(e: urllib.error.HTTPError) -> str:
    try:
        return json.loads(e.read().decode("utf-8")).get("error") or f"HTTP {e.code}"
    except Exception:
        return f"HTTP {e.code}"
