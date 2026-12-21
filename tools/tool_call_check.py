"""Does the conversation model pick the right tool? (silent, no audio)

Run:  python tools/tool_call_check.py [MODEL]
Uses the persona from data/settings.yaml with the coordinator's tool rules.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_assistant.config import SettingsStore, data_dir  # noqa: E402
from voice_assistant.llm.conversation import NUDGE, _PROMISE  # noqa: E402

try:
    from voice_assistant.tasks.tools import TOOL_RULES, TOOLS  # noqa: E402
except ImportError:  # before the coordinator exists
    TOOL_RULES, TOOLS = "", []

CASES = [
    ("Build me a landing page for my bakery with a contact form", "delegate_task"),
    ("Write a Python script that renames all my photos by date", "delegate_task"),
    ("Research the best budget microphones under 100 dollars and write up a comparison", "delegate_task"),
    ("What is the capital of Portugal?", None),
    ("Tell me a joke about programmers", None),
    ("How is the bakery site coming along?", "task_status"),
    ("What is Hermes doing right now?", "task_status"),
    ("Tell Hermes to stop working on the bakery site", "stop_task"),
    ("Actually make the bakery site blue instead of green", "change_task"),
    ("I had a rough day honestly", None),
    ("Can you explain what a closure is in JavaScript?", None),
    ("Yes, go ahead with that plan", "approve_plan"),
]
RUNNING = "\n\nBackground tasks you are running for the user:\n- Bakery landing page [running]. Latest: wrote index.html."
PROPOSED = "\n\nBackground tasks you are running for the user:\n- Bakery landing page [waiting for the user to approve the plan]."


def main() -> None:
    settings = SettingsStore(data_dir() / "settings.yaml").load()
    model = sys.argv[1] if len(sys.argv) > 1 else settings.assistant.model
    persona = settings.assistant.persona
    ok = 0
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    for text, want in [c for c in CASES for _ in range(repeats)]:
        extra = PROPOSED if want == "approve_plan" else RUNNING if want in ("task_status", "stop_task", "change_task") else ""
        body = {"model": model, "stream": False, "think": False, "tools": TOOLS,
                "messages": [{"role": "system", "content": persona + TOOL_RULES + extra},
                             {"role": "user", "content": text}],
                "options": {"num_ctx": settings.assistant.num_ctx, "temperature": settings.assistant.temperature}}
        t = time.perf_counter()
        req = urllib.request.Request(settings.assistant.ollama_url + "/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=120).read())
        dt = time.perf_counter() - t
        calls = r["message"].get("tool_calls") or []
        nudged = ""
        if not calls and _PROMISE.search(r["message"]["content"] or ""):   # the app's safety net
            body["messages"] += [{"role": "assistant", "content": r["message"]["content"]},
                                 {"role": "user", "content": NUDGE}]
            req = urllib.request.Request(settings.assistant.ollama_url + "/api/chat", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            r2 = json.loads(urllib.request.urlopen(req, timeout=120).read())
            calls = r2["message"].get("tool_calls") or []
            nudged = " (after nudge)"
            dt = time.perf_counter() - t
        got = calls[0]["function"]["name"] if calls else None
        ok += got == want
        detail = (json.dumps(calls[0]["function"]["arguments"])[:170] if calls
                  else r["message"]["content"][:80].replace("\n", " "))
        print(f"{'OK ' if got == want else 'BAD'} {dt:5.2f}s {text[:46]!r} -> {got}{nudged} {detail}")
    print(f"{model}: {ok}/{len(CASES) * repeats} correct")


if __name__ == "__main__":
    main()
