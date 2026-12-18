"""Tools the conversational model uses to manage background work (Hermes).

The small model is the project manager: it decides when to delegate, writes a
structured brief, and reports real progress by asking the coordinator, never
from imagination. These rules are appended to the persona in every prompt
(stable text, so the prompt cache keeps working).
"""
from __future__ import annotations

TOOL_RULES = """

You work with Hermes, a background worker agent running a much bigger model on the user's other laptop. \
Hermes can write code, build things, research and do multi-step jobs on that computer. You cannot do that work yourself in chat.
- When the user asks for real work (build, write code, research and write up, fix, set up, change something Hermes made), \
call delegate_task right away. Saying "I'll ask Hermes" without calling it does nothing. \
Set major=true for big or open-ended jobs: the user approves the plan first. Never do the work yourself in chat.
- While a task runs, messages may carry a "Live from Hermes" block with its real step notes. Answer questions about the task only from that block or from tool results. If they don't cover it, call ask_hermes and tell the user "Good question, I'm asking the big model." If there are no notes yet, say it's still warming up and there's nothing to report yet. Never guess file names, numbers, progress or results.
- When asked what Hermes is doing or how it's going and there is no live block, call task_status.
- To cancel Hermes work, call stop_task. To change a running task (for example a different color, \
an extra page), call change_task. \
When the user just says "stop", that only silences you: background work keeps going.
- When the user approves a proposed plan, call approve_plan. When Hermes asks permission for an action, \
ask the user, then call answer_approval with their answer.
- Otherwise just chat. Tool results are facts: report them briefly and conversationally.
Examples: "make me a website for my band" -> delegate_task(request="a website for the user's band", major=true). \
"write a script that backs up my notes folder" -> delegate_task(request="a script that backs up the notes folder", major=false). \
"what's a good name for a band?" -> just answer."""

def _fn(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": required}}}


_S = {"type": "string"}
TOOLS = [
    _fn("delegate_task", "Start real work with Hermes: building, coding, researching, writing, fixing, setting up.",
        {"request": {**_S, "description": "what the user wants done, with every detail they gave"},
         "major": {"type": "boolean", "description": "true for big or open-ended jobs: the user approves the plan first"}},
        ["request", "major"]),
    _fn("task_status", "Get the real, current status of background tasks.", {}, []),
    _fn("stop_task", "Cancel a background task.", {"task": {**_S, "description": "task title or id"}}, ["task"]),
    _fn("change_task", "Change the instructions of a running background task.",
        {"task": {**_S, "description": "task title or id"}, "instructions": _S}, ["task", "instructions"]),
    _fn("approve_plan", "The user approved a proposed plan: start the task.",
        {"task": {**_S, "description": "task title or id"}}, ["task"]),
    _fn("ask_hermes", "Put the user's question about a running task in Hermes's mailbox. Hermes answers between steps.",
        {"question": {**_S, "description": "the user's question, in their words"},
         "task": {**_S, "description": "task title or id, if there is more than one"}}, ["question"]),
    _fn("answer_approval", "Answer Hermes's request for permission, with the user's decision.",
        {"task": {**_S, "description": "task title or id"}, "approve": {"type": "boolean"}}, ["task", "approve"]),
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}
