"""Bridge from the local voice assistant (and phone app) to Google Antigravity."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from .config import data_dir

BRAIN_DIR = Path.home() / ".gemini" / "antigravity" / "brain"


def load_connection(config_path: Path | None = None) -> tuple[str, str]:
    """Return (ls_address, csrf_token) from environment or data/antigravity.json."""
    addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    token = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if addr and token:
        return addr, token
    path = config_path or (data_dir() / "antigravity.json")
    if path.is_file():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            addr = addr or str(d.get("ls_address", "")).strip()
            token = token or str(d.get("csrf_token", "")).strip()
        except (OSError, ValueError):
            pass
    return addr, token


def _post(addr: str, token: str, method: str, payload: dict, timeout: float = 15.0) -> dict:
    url = f"http://{addr}/product.v1.ConversationService/{method}"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": token,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_last_reply(conv_id: str, brain_dir: Path = BRAIN_DIR) -> str:
    """Extract the last PLANNER_RESPONSE content from Antigravity's transcript.jsonl."""
    transcript = brain_dir / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    if not transcript.is_file():
        return ""
    last = ""
    for line in transcript.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("type") == "PLANNER_RESPONSE":
            text = str(entry.get("content") or "").strip()
            if text:
                last = text
    return last


def ask(
    prompt: str,
    model: str = "flash",
    timeout_s: float = 120.0,
    config_path: Path | None = None,
    brain_dir: Path = BRAIN_DIR,
) -> str:
    """Send a prompt to Google Antigravity and return its reply text."""
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Prompt is empty.")
    addr, token = load_connection(config_path)
    if not addr or not token:
        raise RuntimeError("Antigravity is not connected (missing LS address or CSRF token).")
    created = _post(
        addr,
        token,
        "CreateConversation",
        {
            "title": "Phone Assistant",
            "model": model,
            "tags": ["voice-assistant-phone"],
            "prompt": [{"text": prompt}],
        },
    )
    conv = created.get("conversation") or {}
    conv_id = str(conv.get("id") or "")
    if not conv_id:
        raise RuntimeError("Antigravity did not return a conversation ID.")
    deadline = time.monotonic() + timeout_s
    summary = ""
    while time.monotonic() < deadline:
        info = _post(addr, token, "GetConversation", {"conversationId": conv_id})
        state = info.get("state") or {}
        summary = str(state.get("summary") or "")
        if state.get("runState") == "RUN_STATE_IDLE":
            break
        time.sleep(0.8)
    reply = read_last_reply(conv_id, brain_dir=brain_dir)
    return reply or summary or "Antigravity finished without a text reply."
