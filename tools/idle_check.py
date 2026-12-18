"""Real-model check: with Hermes idle, the chat model must not claim Hermes is busy.

Run on the voice laptop:  PYTHONPATH=src .venv/bin/python tools/idle_check.py
"""
from __future__ import annotations

import threading
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_assistant.config import SettingsStore, data_dir  # noqa: E402
from voice_assistant.llm.conversation import AgentCallbacks, ConversationAgent  # noqa: E402
from voice_assistant.tasks.coordinator import Brief, TaskCoordinator  # noqa: E402
from voice_assistant.tasks.desk import ToolDesk, live_status  # noqa: E402
from voice_assistant.tasks.tools import TOOL_RULES, TOOLS  # noqa: E402

QUESTIONS = ["running it now.", "Did it work?", "Is Hermes doing my test?", "Tell me a fun fact about owls."]

s = SettingsStore(data_dir() / "settings.yaml").load()
said: list[str] = []
c = TaskCoordinator(None, lambda r, ctx="": Brief(title="x", objective=r), announce=lambda t, x, i: said.append(x))
desk = ToolDesk(c)
for q in QUESTIONS:
    done, out = threading.Event(), {"tools": []}

    def handler(name, args, user, out=out):
        out["tools"].append(name)
        return desk(name, args, user)

    a = ConversationAgent(s.assistant, AgentCallbacks(on_reply_done=lambda rid, text, m, out=out, done=done:
                                                      (out.update(t=text), done.set())),
                          tools=TOOLS, tool_handler=handler, tool_rules=TOOL_RULES,
                          live_note=lambda x: live_status(c, x), promise_hook=desk.kept_promise)
    n = len(said)
    a.submit(q)
    done.wait(120)
    a.close()
    print(f"Q: {q}\n  A: {out.get('t', '')[:220]}\n  tools={out['tools']} corrections={said[n:]}", flush=True)
