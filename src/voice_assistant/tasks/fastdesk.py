"""Runs the chat model's fast tools (fasttools.py) on the right laptop, without Hermes.

Safety rules applied here, on top of the folder rules in FastTools:
* ``confirm=true`` (overwrite or edit an existing file) only counts when the user's own latest words
  say yes; otherwise it is treated as false, so the tool asks first.
* A file the running Hermes task touched in the last 10 minutes is not written (no clashing edits).
* Two failures in a row: the result tells the model to offer the job to Hermes, with what was tried.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Callable

from ..fasttools import FAST_NAMES, FastTools, redact

log = logging.getLogger(__name__)

_OTHER = re.compile(r"\b(other|worker|second|windows|hermes'?s?|3520)\b", re.I)
_THIS = re.compile(r"\b(this|here|local|linux|mint|3591|assistant'?s?)\b", re.I)

# Requests a fast tool can do in one step. Used to keep simple jobs away from Hermes.
_SIMPLE = re.compile(
    r"^\W*(?:(?:please|can you|could you|would you|hey|ok(?:ay)?|now)\W+)*"
    r"(?:create|make|write|save|put|add)\b(?:(?!\b(?:script|program|app|website|site|code|function|game|"
    r"research|report on|essay|analysis)\b).){0,80}\b(?:text |txt |\.txt |)(?:file|note)\b"
    r"|^\W*(?:(?:please|can you|could you|hey)\W+)*(?:read|show|open|list|find|search for|look for)\b.{0,60}"
    r"\b(?:file|folder|directory|desktop|documents|downloads)\b"
    r"|\bhow much (?:memory|ram|disk|space|storage)\b|\b(?:free|available) (?:memory|ram|disk|space)\b"
    r"|^\W*(?:(?:please|can you|could you|hey)\W+)*open (?:the )?(?:calculator|browser|file manager|text editor|"
    r"terminal|vs ?code|notepad|explorer)\b"
    r"|^\W*(?:(?:please|can you|could you|hey|now)\W+)*(?:un)?mute\b", re.I | re.S)
_NAMES_HERMES = re.compile(r"\b(hermes|big model|worker agent)\b", re.I)


def simple_request(text: str) -> bool:
    """True when the request is one fast-tool operation and the user didn't ask for Hermes by name."""
    return bool(_SIMPLE.search(text or "")) and not _NAMES_HERMES.search(text or "")


def which_computer(value: str | None) -> str:
    v = (value or "").strip()
    if _OTHER.search(v):
        return "other"
    return "this"


class FastDesk:
    def __init__(self, local: FastTools, remote_fn: Callable[[], object | None],
                 says_yes: Callable[[str], bool], busy_files: Callable[[], set[str]] = set,
                 logs_fn: Callable[[str, int], list[str]] | None = None,
                 on_action: Callable[[str, dict, dict], None] = lambda n, a, r: None):
        self.local = local
        self.remote_fn = remote_fn            # -> RemoteModels for the worker laptop, or None
        self.says_yes = says_yes
        self.busy_files = busy_files          # lower-case file names Hermes touched recently
        self.logs_fn = logs_fn
        self.on_action = on_action            # journal hook (name, args, result)
        self.fails = 0
        self.tracker = None

    def handles(self, name: str) -> bool:
        return name in FAST_NAMES or name == "read_log"

    def __call__(self, name: str, args: dict, user_text: str) -> str:
        args = dict(args or {})
        if name == "read_log":
            return self._read_log(args)
        if args.get("confirm") and not self.says_yes(user_text):
            args["confirm"] = False           # only the user's own yes allows an overwrite
        where = which_computer(args.get("computer"))
        if name in ("write_file", "edit_file"):
            fname = re.split(r"[\\/]", str(args.get("path", "")))[-1].lower()
            if fname and fname in self.busy_files():
                res = {"ok": False, "refused": True,
                       "error": f"Hermes is working on a file named {fname} right now, so I won't change it at "
                                f"the same time. Wait for Hermes, or tell Hermes about the change instead."}
                return self._finish(name, args, res, where)
        t0 = time.perf_counter()
        tracker = self.tracker
        tid = tracker.start_fast_task(name, args, where) if tracker else None
        try:
            if where == "other":
                remote = self.remote_fn()
                if remote is None:
                    res = {"ok": False, "error": "The other laptop's tool service isn't set up (no models_url/key)."}
                else:
                    res = remote.tool(name, {k: v for k, v in args.items() if k != "computer"})
            else:
                res = self.local.run(name, args)
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        res.setdefault("ms", round((time.perf_counter() - t0) * 1000))
        if tracker:
            tracker.finish_fast_task(tid, name, args, res)
        return self._finish(name, args, res, where)

    # ---- results the model reads ---------------------------------------------------------------
    def _finish(self, name: str, args: dict, res: dict, where: str) -> str:
        label = "the other laptop (3520)" if where == "other" else "this laptop (3591)"
        try:
            self.on_action(name, args, res)
        except Exception:  # noqa: BLE001
            log.exception("journal hook failed")
        log.info("fast tool %s on %s: %s", name, label, "ok" if res.get("ok") else res.get("error", "")[:100])
        if res.get("needs_confirm"):
            self.fails = 0
            extra = f"\nWhat would change:\n{res['diff']}" if res.get("diff") else ""
            return (f"Not changed yet on {label}: {res.get('error')} Ask the user plainly. Only after they say yes, "
                    f"call {name} again with confirm=true.{extra}")
        if not res.get("ok"):
            if not res.get("refused"):
                self.fails += 1
            msg = f"Failed on {label}: {res.get('error', 'unknown error')}"
            if self.fails >= 2:
                msg += (" That's two failures in a row: tell the user plainly what went wrong and offer to hand "
                        "the job to Hermes (delegate_task), including what you tried.")
            return msg
        self.fails = 0
        if name == "write_file":
            how = "Created" if res.get("created") else "Overwrote"
            check = "checked: the contents match" if res.get("verified") else "WARNING: the check didn't match"
            return f"Done on {label}: {how} {res.get('path')} ({res.get('bytes')} bytes); {check}. Took {res.get('ms')} ms."
        if name == "edit_file":
            return f"Done on {label}: changed {res.get('path')}.\n{res.get('diff', '')}"
        img_b64 = res.get("image_base64", "")
        body = {k: v for k, v in res.items() if k not in ("ok", "ms", "computer", "full_path", "image_base64")}
        text = json.dumps(body, ensure_ascii=False, indent=None)
        out = f"Result from {label}: " + redact(text[:3000] + (" ...(cut)" if len(text) > 3000 else ""))
        if img_b64:
            out += f"\n[SCREENSHOT_B64:{img_b64}]"
        return out

    def _read_log(self, args: dict) -> str:
        which = (args.get("log") or "assistant").lower()
        which = {"hermes": "hermes", "models": "models", "model": "models", "prompts": "prompts"}.get(which, "assistant")
        n = max(1, min(int(args.get("lines") or 20), 60))
        if self.logs_fn is None:
            return "Logs aren't available."
        lines = self.logs_fn(which, n)
        return f"Last {len(lines)} lines of the {which} log:\n" + redact("\n".join(l[-300:] for l in lines))[-4000:]
