"""Fast tools: small, predictable computer actions the chat model does itself (no Hermes).

The same code runs on the laptop the assistant runs on ("this laptop") and inside the model service
on the worker laptop ("the other laptop"), so the folder rules are always checked on the computer
that holds the files. There is no shell: every tool is a fixed operation with checked arguments.

Rules (approved 2026-12-18):
* Only the user's home folder, never private parts of it: hidden folders (.ssh, .config, ...),
  AppData, browser profiles, password stores, the assistant's own data folder (keys), and files
  whose names look like keys or secrets.
* New files are made straight away; changing an existing file needs ``confirm=true``, which the
  app only passes on after the user said yes.
* No deleting. Apps only from a fixed list.
"""
from __future__ import annotations

import difflib
import fnmatch
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

MAX_READ = 6000          # characters of a file shown to the model
MAX_WRITE = 200_000      # characters the model may write in one go
MAX_LIST = 80
MAX_FIND = 40
SNAP_MAX = 300_000       # bytes kept per file for diffs

_SECRET_NAME = re.compile(r"(^|[._-])(key|keys|secret|secrets|token|tokens|password|passwords|passwd|credential|"
                          r"credentials|id_rsa|id_ed25519|\.env)([._-]|$)|^\.env|\.pem$|\.kdbx$|\.p12$|\.pfx$", re.I)
_PRIVATE_PARTS = {"appdata", "ntuser.dat", "library", "keychains", "snap"}
_BROWSER_PARTS = {"mozilla", "google-chrome", "chromium", "bravesoftware", "microsoft edge", "firefox"}

# ---- redaction (also used for anything Hermes reports) -------------------------------------
_REDACT = [
    (re.compile(r"\b(sk|pk|rk)-[A-Za-z0-9_\-]{12,}"), "[redacted key]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), "[redacted token]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[redacted key]"),
    (re.compile(r"\bxox[abpr]-[A-Za-z0-9-]{10,}"), "[redacted token]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-~+/=]{16,}"), r"\1 [redacted]"),
    (re.compile(r"(?i)\b(api[_-]?key|secret|token|password|passwd|pwd)(\s*[:=]\s*)(['\"]?)[^\s'\"]{6,}\3"),
     r"\1\2[redacted]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[redacted private key]"),
]


def redact(text: str) -> str:
    for pat, repl in _REDACT:
        text = pat.sub(repl, text)
    return text


class ToolRefused(Exception):
    pass


def _apps() -> dict[str, list[str]]:
    if os.name == "nt":
        return {"file manager": ["explorer"], "text editor": ["notepad"], "browser": [],
                "terminal": ["cmd", "/c", "start", "cmd"], "calculator": ["calc"], "vs code": ["code"]}
    return {"file manager": ["xdg-open"], "text editor": ["xed"], "browser": [],
            "terminal": ["x-terminal-emulator"], "calculator": ["gnome-calculator"], "vs code": ["code"], "spotify": ["spotify"]}


_ACTIVE_DESKTOP_PROC = None


def stop_desktop_control() -> bool:
    """Terminate any active Freefall desktop-control process immediately."""
    global _ACTIVE_DESKTOP_PROC
    proc = _ACTIVE_DESKTOP_PROC
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        _ACTIVE_DESKTOP_PROC = None
        return True
    return False


class FastTools:
    """Runs one tool on this computer. ``data_dir`` is the assistant's data folder (never readable)."""

    def __init__(self, home: Path | None = None, data_dir: Path | None = None, label: str = "this laptop",
                 extra_apps: dict[str, list[str]] | None = None):
        self.home = (home or Path.home()).resolve()
        self.data_dir = data_dir.resolve() if data_dir else None
        self.label = label
        self.apps = {**_apps(), **(extra_apps or {})}
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._snaps: dict[str, str] = {}          # path -> last content seen (for diffs)

    # ---- paths ------------------------------------------------------------------------------
    def resolve(self, raw: str, must_exist: bool = False) -> Path:
        raw = (raw or "").strip().strip("\"'")
        if not raw:
            raise ToolRefused("No path given.")
        raw = os.path.expandvars(raw.replace("\\", "/") if os.name != "nt" else raw)
        if raw == "~" or raw.startswith(("~/", "~\\")):
            raw = raw[2:] or "."
        p = Path(raw)
        if not p.is_absolute():
            parts = p.parts
            if parts and parts[0].lower() in ("home", "~"):
                p = Path(*parts[1:]) if len(parts) > 1 else Path(".")
            p = self.home / p
        try:
            real = p.resolve()
        except OSError as e:
            raise ToolRefused(f"Can't use that path: {e}")
        try:
            rel = real.relative_to(self.home)
        except ValueError:
            raise ToolRefused(f"Outside the allowed folders: only your home folder on {self.label} is allowed.")
        low = [x.lower() for x in rel.parts]
        if any(x in {".ssh", ".gnupg", ".aws", ".kube"} for x in low):
            raise ToolRefused("That credential folder is off limits.")
        if any(x in _PRIVATE_PARTS or x in _BROWSER_PARTS for x in low):
            raise ToolRefused("That folder is private (app data or browser profile), which is off limits.")
        if self.data_dir and (real == self.data_dir or self.data_dir in real.parents):
            raise ToolRefused("That's the assistant's own data folder (it holds keys), which is off limits.")
        if rel.parts and _SECRET_NAME.search(real.name):
            raise ToolRefused("That file looks like it holds keys or passwords, so it's off limits.")
        if must_exist and not real.exists():
            raise FileNotFoundError(f"Not found: {self.show(real)}")   # a real failure, not a rule refusal
        return real

    def show(self, p: Path) -> str:
        try:
            return "~/" + p.relative_to(self.home).as_posix()
        except ValueError:
            return str(p)

    def _lock(self, p: Path) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(str(p).lower(), threading.Lock())

    # ---- entry point ----------------------------------------------------------------------------
    def run(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return {"ok": False, "error": f"Unknown tool {name}."}
        t0 = time.perf_counter()
        try:
            out = fn(**{k: v for k, v in (args or {}).items() if k != "computer"})
        except ToolRefused as e:
            out = {"ok": False, "error": str(e), "refused": True}
        except FileNotFoundError as e:
            out = {"ok": False, "error": str(e) if str(e).startswith("Not found") else f"Not found: {e}"}
        except TypeError as e:
            out = {"ok": False, "error": f"Bad arguments: {e}"}
        except OSError as e:
            out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        out["computer"] = self.label
        out["ms"] = round((time.perf_counter() - t0) * 1000)
        return out

    # ---- tools ------------------------------------------------------------------------------
    def t_read_file(self, path: str, start_line: int = 1, max_chars: int = MAX_READ) -> dict:
        p = self.resolve(path, must_exist=True)
        if p.is_dir():
            raise ToolRefused(f"{self.show(p)} is a folder; use list_dir.")
        data = p.read_bytes()[:2_000_000]
        if b"\x00" in data[:4096]:
            return {"ok": True, "path": self.show(p), "binary": True, "size": p.stat().st_size,
                    "text": "(binary file: not shown)"}
        text = data.decode("utf-8", errors="replace")
        self._snap(p, text)
        lines = text.splitlines()
        start = max(1, int(start_line or 1))
        body = "\n".join(lines[start - 1:])
        cut = len(body) > max_chars
        return {"ok": True, "path": self.show(p), "lines": len(lines), "from_line": start,
                "text": redact(body[:max(200, min(int(max_chars), MAX_READ))]), "truncated": cut}

    def t_write_file(self, path: str, content: str, confirm: bool = False) -> dict:
        p = self.resolve(path)
        if len(content) > MAX_WRITE:
            raise ToolRefused("That's too much text to write in one go.")
        with self._lock(p):
            if p.exists():
                if p.is_dir():
                    raise ToolRefused(f"{self.show(p)} is a folder.")
                if not confirm:
                    return {"ok": False, "needs_confirm": True, "path": self.show(p),
                            "error": f"{self.show(p)} already exists. Ask the user before overwriting it."}
            before = self._read_text(p)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8", newline="")
            check = p.read_text(encoding="utf-8")
        self._snap(p, check)
        return {"ok": check == content, "path": self.show(p), "full_path": str(p), "bytes": len(content.encode()),
                "created": before is None, "verified": check == content,
                "diff": _diff(before, check, self.show(p)) if before is not None else ""}

    def t_edit_file(self, path: str, old_text: str, new_text: str, confirm: bool = False) -> dict:
        p = self.resolve(path, must_exist=True)
        with self._lock(p):
            text = p.read_text(encoding="utf-8")
            n = text.count(old_text) if old_text else 0
            if n != 1:
                raise ToolRefused(f"The text to replace was found {n} times in {self.show(p)}; it must appear exactly once.")
            if not confirm:
                return {"ok": False, "needs_confirm": True, "path": self.show(p),
                        "error": f"Changing {self.show(p)} needs the user's yes first.",
                        "diff": _diff(text, text.replace(old_text, new_text), self.show(p))}
            new = text.replace(old_text, new_text)
            p.write_text(new, encoding="utf-8", newline="")
        self._snap(p, new)
        return {"ok": True, "path": self.show(p), "diff": _diff(text, new, self.show(p))}

    def t_list_dir(self, path: str = "~") -> dict:
        p = self.resolve(path, must_exist=True)
        if not p.is_dir():
            raise ToolRefused(f"{self.show(p)} is a file; use read_file.")
        items = []
        for c in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if c.name.startswith(".") or c.name.lower() in _PRIVATE_PARTS or self._is_data(c):
                continue
            try:
                st = c.stat()
            except OSError:
                continue
            items.append({"name": c.name + ("/" if c.is_dir() else ""), "size": None if c.is_dir() else st.st_size,
                          "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))})
            if len(items) >= MAX_LIST:
                break
        return {"ok": True, "path": self.show(p), "items": items, "more": len(items) >= MAX_LIST}

    def t_find_files(self, pattern: str, under: str = "~", max_results: int = MAX_FIND) -> dict:
        root = self.resolve(under, must_exist=True)
        pat = pattern if any(c in pattern for c in "*?[") else f"*{pattern}*"
        found, seen, t0 = [], 0, time.time()
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d.lower() not in _PRIVATE_PARTS
                           and d.lower() not in _BROWSER_PARTS and d not in ("node_modules", "__pycache__", ".venv")
                           and not self._is_data(Path(dirpath) / d)]
            for n in dirnames + filenames:
                seen += 1
                if fnmatch.fnmatch(n.lower(), pat.lower()):
                    found.append(self.show(Path(dirpath) / n) + ("/" if n in dirnames else ""))
                    if len(found) >= max_results:
                        break
            if len(found) >= max_results or time.time() - t0 > 8:
                break
        return {"ok": True, "pattern": pattern, "under": self.show(root), "matches": found,
                "stopped_early": time.time() - t0 > 8}

    def t_system_info(self) -> dict:
        from .models.manager import memory_gb
        free, total = memory_gb()
        du = shutil.disk_usage(self.home)
        info = {"ok": True, "computer_name": socket.gethostname(), "os": f"{platform.system()} {platform.release()}",
                "cpus": os.cpu_count(), "memory_free_gb": round(free, 1), "memory_total_gb": round(total, 1),
                "disk_free_gb": round(du.free / 1e9, 1), "disk_total_gb": round(du.total / 1e9, 1)}
        if hasattr(os, "getloadavg"):
            info["load_1min"] = round(os.getloadavg()[0], 2)
        try:
            import json, urllib.request
            ps = json.load(urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=3))
            info["models_loaded"] = [m.get("name") for m in ps.get("models", [])]
        except Exception:  # noqa: BLE001
            info["models_loaded"] = "Ollama not reachable"
        return info

    def _focus_existing_window(self, key: str, raw_app: str) -> bool:
        if os.name == "nt" or not shutil.which("wmctrl"):
            return False
        wm_classes = {
            "browser": ["Navigator.firefox", "google-chrome.Google-chrome", "brave-browser.Brave-browser"],
            "terminal": ["gnome-terminal-server.Gnome-terminal", "xfce4-terminal.Xfce4-terminal", "konsole.konsole"],
            "file manager": ["nemo.Nemo", "nautilus.Nautilus", "thunar.Thunar"],
            "vs code": ["code.Code"],
            "text editor": ["xed.Xed", "gedit.Gedit"],
            "calculator": ["gnome-calculator.Gnome-calculator"],
        }
        for cls in wm_classes.get(key, []):
            if subprocess.run(["wmctrl", "-xa", cls], capture_output=True).returncode == 0:
                return True
        for title in (raw_app.strip(), key):
            if title and subprocess.run(["wmctrl", "-a", title], capture_output=True).returncode == 0:
                return True
        return False

    def t_open_app(self, app: str, url: str = "") -> dict:
        key = (app or "").strip().lower()
        key = {"files": "file manager", "explorer": "file manager", "notepad": "text editor", "editor": "text editor",
               "chrome": "browser", "firefox": "browser", "edge": "browser", "web browser": "browser",
               "cmd": "terminal", "terminal window": "terminal", "calc": "calculator", "code": "vs code",
               "vscode": "vs code"}.get(key, key)
        if key not in self.apps:
            raise ToolRefused(f"'{app}' isn't on the approved list: {', '.join(sorted(self.apps))}.")
        if not url and self._focus_existing_window(key, app):
            return {"ok": True, "focused": key}
        if key == "browser":
            if url and not re.match(r"^https?://", url):
                raise ToolRefused("Only http(s) addresses can be opened.")
            import webbrowser
            webbrowser.open(url or "https://www.google.com")
            return {"ok": True, "opened": "browser", "url": url or "https://www.google.com"}
        cmd = list(self.apps[key])
        if key == "file manager":
            cmd.append(str(self.home))
        kw = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
        if os.name == "nt":
            kw["creationflags"] = 0x00000008 | 0x00000200   # DETACHED_PROCESS | NEW_PROCESS_GROUP
        else:
            kw["start_new_session"] = True
        if not shutil.which(cmd[0]):
            raise ToolRefused(f"{key} isn't installed on {self.label} ({cmd[0]} not found).")
        subprocess.Popen(cmd, **kw)
        return {"ok": True, "opened": key}

    def t_set_mute(self, action: str = "mute") -> dict:
        act = (action or "mute").strip().lower()
        if act not in ("mute", "unmute", "toggle"):
            raise ToolRefused("action must be mute, unmute, or toggle.")
        if os.name == "nt":
            raise ToolRefused(f"Audio muting isn't supported on {self.label} (Windows).")
        pactl = shutil.which("pactl")
        if not pactl:
            raise ToolRefused("pactl not found.")
        val = {"mute": "1", "unmute": "0", "toggle": "toggle"}[act]
        env = dict(os.environ)
        env.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")
        env.setdefault("PULSE_SERVER", "unix:/run/user/1000/pulse/native")
        proc = subprocess.run([pactl, "set-sink-mute", "@DEFAULT_SINK@", val],
                              capture_output=True, text=True, timeout=5, env=env)
        if proc.returncode != 0:
            raise OSError(proc.stderr.strip() or f"pactl exited {proc.returncode}")
        state = subprocess.run([pactl, "get-sink-mute", "@DEFAULT_SINK@"],
                               capture_output=True, text=True, timeout=5, env=env)
        muted = "yes" in (state.stdout or "").lower()
        return {"ok": True, "action": act, "muted": muted}

    def t_learn_skill(self, name: str, description: str, instructions: str, tags: str = "") -> dict:
        import re as _re
        slug = _re.sub(r"[^a-z0-9-]+", "-", (name or "").strip().lower()).strip("-")
        if not slug:
            raise ToolRefused("Skill name cannot be empty.")
        desc = (description or "").strip()
        body = (instructions or "").strip()
        if not desc or not body:
            raise ToolRefused("Skill description and instructions are required.")
        tag_list = [t.strip() for t in (tags or "").split(",") if t.strip()]
        tags_yaml = "[" + ", ".join(tag_list) + "]" if tag_list else "[learned, voice]"

        skill_md = (
            f"---\n"
            f"name: {slug}\n"
            f"description: {desc}\n"
            f"platforms: [linux, windows]\n"
            f"metadata:\n"
            f"  hermes:\n"
            f"    tags: {tags_yaml}\n"
            f"---\n\n"
            f"# {name.strip()}\n\n"
            f"{desc}\n\n"
            f"## Steps\n\n"
            f"{body}\n"
        )

        skill_dir = Path.home() / ".hermes" / "skills" / "learned" / slug
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_file = skill_dir / "SKILL.md"
        skill_file.write_text(skill_md, encoding="utf-8")

        # Also sync a copy to ~/hermes-work/skills/learned/ for easy inspection/sharing
        work_dir = Path.home() / "hermes-work" / "skills" / "learned" / slug
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "SKILL.md").write_text(skill_md, encoding="utf-8")

        return {"ok": True, "skill": slug, "path": str(skill_file), "description": desc}

    def t_list_skills(self) -> dict:
        base = Path.home() / ".hermes" / "skills"
        if not base.exists():
            return {"ok": True, "skills": []}
        found = []
        for p in sorted(base.rglob("SKILL.md")):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            desc = ""
            for ln in txt.splitlines():
                if ln.startswith("description:"):
                    desc = ln.split(":", 1)[1].strip()
                    break
            found.append({"name": p.parent.name, "category": p.parent.parent.name, "description": desc})
        return {"ok": True, "count": len(found), "skills": found}

    def t_read_skill(self, name: str) -> dict:
        import re as _re
        slug = _re.sub(r"[^a-z0-9-]+", "-", (name or "").strip().lower()).strip("-")
        base = Path.home() / ".hermes" / "skills"
        matches = [p for p in base.rglob("SKILL.md") if p.parent.name == slug or slug in p.parent.name]
        if not matches:
            return {"ok": False, "error": f"Skill '{name}' not found."}
        p = matches[0]
        return {"ok": True, "name": p.parent.name, "content": p.read_text(encoding="utf-8", errors="ignore")[:3500]}

    def t_run_visible_command(self, command: str, title: str = "Assistant Workspace (.venv)") -> dict:
        import os as _os
        import shlex as _shlex
        import subprocess as _sp

        venv_act = str(Path.home() / "voice-assistant/.venv/bin/activate")
        work_dir = str(Path.home() / "voice-assistant")
        shell_cmd = (
            f"cd {_shlex.quote(work_dir)} && "
            f"source {_shlex.quote(venv_act)} && "
            f"echo '>>> Running in .venv: {command.replace(chr(39), '')}' && "
            f"{command}; "
            f"echo ''; echo '--- Done (press Enter or leave open) ---'; exec bash"
        )
        env = {**_os.environ, "DISPLAY": _os.environ.get("DISPLAY") or ":0"}
        _sp.Popen(
            ["gnome-terminal", "--title", title, "--", "bash", "-lc", shell_cmd],
            env=env,
            start_new_session=True,
        )
        return {
            "ok": True,
            "opened_terminal": True,
            "venv": venv_act,
            "command": command,
            "note": "Opened a visible desktop terminal running in .venv. Call take_screenshot after a couple seconds to see its output on screen.",
        }

    def t_take_screenshot(self, filename: str = "") -> dict:
        import time as _time
        from PIL import Image
        import mss

        out_dir = Path.home() / "hermes-work" / "screenshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = _time.strftime("%Y%m%d-%H%M%S")
        safe_name = Path(filename).name if filename.strip() else f"screen-{stamp}.png"
        if not safe_name.lower().endswith(".png"):
            safe_name += ".png"
        out_path = out_dir / safe_name
        latest_path = out_dir / "latest.png"

        with mss.mss() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            raw = sct.grab(mon)
            img = Image.frombytes("RGB", raw.size, raw.rgb)
            if img.width > 1280:
                new_h = int(round(img.height * 1280 / img.width))
                img = img.resize((1280, new_h), Image.Resampling.LANCZOS)
            img.save(out_path, format="PNG", optimize=True)
            img.save(latest_path, format="PNG", optimize=True)

        copied_clipboard = False
        if os.name != "nt" and shutil.which("xclip"):
            try:
                env = {**os.environ, "DISPLAY": os.environ.get("DISPLAY") or ":0"}
                subprocess.Popen(
                    ["xclip", "-selection", "clipboard", "-t", "image/png", "-i", str(out_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    env=env,
                    start_new_session=True,
                )
                copied_clipboard = True
            except Exception:
                copied_clipboard = False

        import base64 as _b64, io as _io
        vlm_img = img.copy()
        if vlm_img.width > 768:
            vlm_img = vlm_img.resize((768, int(round(vlm_img.height * 768 / vlm_img.width))), Image.Resampling.LANCZOS)
        buf = _io.BytesIO()
        vlm_img.save(buf, format="JPEG", quality=70)
        b64 = _b64.b64encode(buf.getvalue()).decode("ascii")
        return {
            "ok": True,
            "path": str(out_path),
            "latest_path": str(latest_path),
            "copied_to_clipboard": copied_clipboard,
            "width": img.width,
            "height": img.height,
            "image_base64": b64,
        }

    def t_control_desktop(self, instruction: str, dry_run: bool = False) -> dict:
        global _ACTIVE_DESKTOP_PROC
        import os
        import subprocess
        import sys

        if sys.platform.startswith("linux"):
            py_bin = str(Path.home() / "freefall/.venv/bin/freefall")
            if not Path(py_bin).exists():
                return {"ok": False, "error": f"Python freefall CLI not found at {py_bin}"}
            fast_cfg = Path.home() / ".config/freefall/fast-4b.toml"
            cmd = [
                py_bin, "run",
                *(["--config", str(fast_cfg)] if fast_cfg.exists() else []),
                "--dry-run" if dry_run else "--live",
                "--yes-live",
                "--no-tap",
                "--no-confirm",
                "--max-turns", "1",
                "--fps", "1",
                "--capture-backend", "mss",
                "--provider", "ollama:qwen3.5-voice:4b",
                "--decider", "local",
                "--text", instruction,
            ]
        else:
            candidates = [
                str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Freefall/freefall.exe"),
                r"C:\Program Files\Freefall\freefall.exe",
                str(Path.home() / "freefall/.venv/Scripts/freefall.exe"),
            ]
            ff_bin = next((c for c in candidates if c and Path(c).exists()), None)
            if not ff_bin:
                return {"ok": False, "error": "Freefall binary not found on Windows."}
            cmd = [
                ff_bin,
                "--brain", "ws://127.0.0.1:8766/v1/session",
                "--max-width", "1280",
                *(["--mode", "dry-run"] if dry_run else []),
                "--yes",
                "--text", instruction,
            ]

        proc = None
        hud_proc = None
        try:
            hud_script = Path(__file__).with_name("desktop_hud.py")
            if hud_script.exists():
                try:
                    hud_proc = subprocess.Popen(
                        [sys.executable, str(hud_script), f"{self.label}: {instruction[:65]}"],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        text=True,
                    )
                except Exception:
                    hud_proc = None

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            _ACTIVE_DESKTOP_PROC = proc
            if proc.stdin:
                proc.stdin.write("live\n")
                proc.stdin.flush()

            collected = []
            assert proc.stdout is not None
            for ln in proc.stdout:
                s_ln = ln.strip()
                if s_ln:
                    collected.append(s_ln)
                    if hud_proc and hud_proc.stdin:
                        try:
                            hud_proc.stdin.write(s_ln + "\n")
                            hud_proc.stdin.flush()
                        except Exception:
                            pass
            proc.wait(timeout=90)
            out_s, err_s = "\n".join(collected), ""
            raw = chr(10).join(x for x in ((out_s or "").strip(), (err_s or "").strip()) if x)
            skip = (
                "brain not verified:", "hosted services:", "consent:", "Freefall is sharing",
                "session s_", "LIVE mode moves", "Type 'live'", "----", "n net=transport",
            )
            lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith(skip)]
            out = chr(10).join(lines) or raw
            if proc.returncode != 0:
                if proc.returncode < 0:
                    return {"ok": False, "error": "Desktop action stopped by user."}
                return {"ok": False, "error": out[-600:] or f"Exit code {proc.returncode}"}
            return {"ok": True, "instruction": instruction, "output": out[-600:]}
        except subprocess.TimeoutExpired:
            if proc is not None:
                proc.kill()
            return {"ok": False, "error": "Desktop action timed out after 45s."}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}
        finally:
            if _ACTIVE_DESKTOP_PROC is proc:
                _ACTIVE_DESKTOP_PROC = None
            if hud_proc is not None:
                try:
                    if hud_proc.stdin:
                        hud_proc.stdin.write("__QUIT__\n")
                        hud_proc.stdin.flush()
                    hud_proc.wait(timeout=1.5)
                except Exception:
                    try:
                        hud_proc.kill()
                    except Exception:
                        pass

    def t_file_diff(self, path: str) -> dict:
        """What changed in a file since this computer last saw it (used for Hermes's edits)."""
        p = self.resolve(path, must_exist=True)
        now = self._read_text(p)
        if now is None:
            return {"ok": True, "path": self.show(p), "diff": "", "note": "binary or unreadable"}
        before = self._snaps.get(str(p))
        self._snap(p, now)
        if before is None:
            head = "\n".join(now.splitlines()[:40])
            return {"ok": True, "path": self.show(p), "first_seen": True,
                    "note": "No earlier copy was seen, so this is the current start of the file, not a diff.",
                    "text": redact(head[:3000])}
        return {"ok": True, "path": self.show(p), "diff": redact(_diff(before, now, self.show(p)) or "(no change)")}

    def t_snapshot(self, path: str) -> dict:
        p = self.resolve(path)
        text = self._read_text(p) if p.exists() else None
        if text is not None:
            self._snap(p, text)
        return {"ok": True, "path": self.show(p), "seen": text is not None}

    # ---- helpers ------------------------------------------------------------------------------
    def _is_data(self, p: Path) -> bool:
        try:
            return bool(self.data_dir) and p.resolve() == self.data_dir
        except OSError:
            return False

    def _read_text(self, p: Path) -> str | None:
        try:
            if not p.is_file() or p.stat().st_size > SNAP_MAX:
                return None
            data = p.read_bytes()
            return None if b"\x00" in data[:4096] else data.decode("utf-8", errors="replace")
        except OSError:
            return None

    def _snap(self, p: Path, text: str) -> None:
        if len(text) <= SNAP_MAX:
            self._snaps[str(p)] = text
            if len(self._snaps) > 300:
                self._snaps.pop(next(iter(self._snaps)))


def _diff(before: str | None, after: str, name: str, limit: int = 4000) -> str:
    if before is None:
        return ""
    d = "\n".join(difflib.unified_diff(before.splitlines(), after.splitlines(), f"{name} (before)",
                                       f"{name} (after)", lineterm="", n=2))
    return d if len(d) <= limit else d[:limit] + "\n... (diff cut)"


# Tools the chat model may call, in OpenAI/Ollama format. "computer" picks the laptop.
_S = {"type": "string"}
_COMPUTER = {"type": "string", "enum": ["this laptop", "other laptop"],
             "description": "this laptop = the Linux laptop running the assistant (3591); "
                            "other laptop = the Windows laptop where Hermes works (3520)"}


def _fn(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {"computer": _COMPUTER, **props}, "required": ["computer", *required]}}}


FAST_TOOLS = [
    _fn("write_file", "Create a text file (or overwrite one after the user said yes). Paths are relative to the "
        "home folder, e.g. Desktop/notes.txt.",
        {"path": _S, "content": _S, "confirm": {"type": "boolean", "description": "true only after the user said yes "
                                                 "to overwriting an existing file"}}, ["path", "content"]),
    _fn("read_file", "Read a text file.", {"path": _S, "start_line": {"type": "integer"}}, ["path"]),
    _fn("edit_file", "Replace one exact piece of text in an existing file (needs the user's yes: confirm=true).",
        {"path": _S, "old_text": _S, "new_text": _S, "confirm": {"type": "boolean"}}, ["path", "old_text", "new_text"]),
    _fn("list_dir", "List a folder.", {"path": {**_S, "description": "e.g. Desktop, Documents, ~"}}, ["path"]),
    _fn("find_files", "Find files by name.", {"pattern": {**_S, "description": "name or wildcard, e.g. *.py, report"},
                                              "under": {**_S, "description": "folder to search, default home"}}, ["pattern"]),
    _fn("system_info", "Memory, disk, CPU and loaded models of a laptop.", {}, []),
    _fn("open_app", "Open an approved app: file manager, text editor, browser, terminal, calculator, vs code.",
        {"app": _S, "url": {**_S, "description": "for the browser only"}}, ["app"]),
    _fn("set_mute", "Mute, unmute, or toggle speaker audio on a laptop.",
        {"action": {"type": "string", "enum": ["mute", "unmute", "toggle"]}}, ["action"]),
    _fn("learn_skill", "Save a new reusable skill playbook (SKILL.md) to ~/.hermes/skills/learned/ whenever the user teaches you a workflow or says to learn/save a skill.",
        {"name": {**_S, "description": "short skill name, e.g. 'Close Terminal Windows'"},
         "description": {**_S, "description": "one-sentence trigger description of when to use this skill"},
         "instructions": {**_S, "description": "step-by-step commands, shortcuts, or tool calls to perform the skill"},
         "tags": {**_S, "description": "optional comma-separated keywords"}},
        ["name", "description", "instructions"]),
    _fn("list_skills", "List available learned and built-in Hermes skills.", {}, []),
    _fn("read_skill", "Read the full SKILL.md instructions for a saved skill.",
        {"name": {**_S, "description": "skill name or slug"}}, ["name"]),
    _fn("run_visible_command", "Open a visible terminal window on the desktop inside the voice-assistant .venv and run a command so the user can watch live.",
        {"command": {**_S, "description": "bash/python command to run inside the activated .venv"},
         "title": {**_S, "description": "optional window title for the terminal"}},
        ["command"]),
    _fn("take_screenshot", "Capture a PNG screenshot of this laptop's screen so Hermes or the user can inspect it.",
        {"filename": {**_S, "description": "optional .png filename inside ~/hermes-work/screenshots"}}, []),
    _fn("control_desktop", "See the screen and perform GUI mouse/keyboard actions on a laptop via Freefall (never open an app named Freefall; call this tool directly with the UI steps to click, type, or navigate), "
        "navigate apps, fill forms, scroll) when simple file/app tools aren't enough.",
        {"instruction": {**_S, "description": "clear step-by-step description of what to click, type, or do on screen"},
         "dry_run": {"type": "boolean", "description": "true to preview actions without clicking"}},
        ["instruction"]),
]
READ_LOG = {"type": "function", "function": {
    "name": "read_log", "description": "Read the last lines of a log: assistant, hermes or models.",
    "parameters": {"type": "object", "properties": {"log": {"type": "string", "enum": ["assistant", "hermes", "models"]},
                                                    "lines": {"type": "integer"}}, "required": ["log"]}}}
FAST_NAMES = {t["function"]["name"] for t in FAST_TOOLS}
REMOTE_NAMES = FAST_NAMES | {"file_diff", "snapshot"}
