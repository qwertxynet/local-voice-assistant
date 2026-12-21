"""Tools the conversational model uses to manage background work (Hermes).

The small model is the project manager: it decides when to delegate, writes a
structured brief, and reports real progress by asking the coordinator, never
from imagination. These rules are appended to the persona in every prompt
(stable text, so the prompt cache keeps working).
"""
from __future__ import annotations

TOOL_RULES = """
Quick tools (either laptop): write_file, read_file, edit_file, list_dir, find_files, system_info, open_app, set_mute, control_desktop, read_log, take_screenshot, run_visible_command. "this laptop" = Linux (3591, default); "other laptop" = Windows (3520). Paths are relative to home.
Hermes (background worker): big Hermes on 3520 (35B) or small Hermes on 3591 (4B); the app asks the user which one, so never pick.
Rules:
- Chat/questions: just answer.
- Simple one-step actions (files, system_info, open_app, mute, read_log): use quick tools immediately, never Hermes. Ask before overwriting existing files (then confirm=true). You cannot delete files.
- Desktop/screen: call take_screenshot to inspect (never open an image viewer). Split multi-step desktop tasks into atomic control_desktop calls (one click/shortcut/text per call), verifying with take_screenshot between steps. Always call open_app first to open/focus windows; use control_desktop only inside an already-focused window.
- Real/multi-step work (code, scripts, research, fixes) or a quick action that failed twice: call delegate_task (major=true for big/open-ended jobs).
- Never say tool/function names to the user; call the tool and report results briefly as facts.
- Running Hermes tasks: answer only from "Live from Hermes" notes or tool results (task_status, journal, show_error, show_diff, read_file). If uncovered, call ask_hermes and say "Good question, I'm asking the big model." Keep facts ("the log shows...") separate from opinions ("my guess is...").
- Control: stop_task cancels ("stop" alone only silences you); change_task updates instructions; approve_plan starts approved plans; answer_approval relays permission answers.
- You are authorized to edit system settings and your own source (e.g. ~/voice-assistant/src/voice_assistant/fasttools.py for approved apps) using read_file/edit_file."""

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
    _fn("journal", "Read Hermes's live task journal: what it did, files, commands, errors. Use for questions about "
        "what Hermes is doing, what changed, what it has done, which files it touches.",
        {"view": {"type": "string", "enum": ["recent", "since_last", "errors", "files", "search", "quick_actions"],
                  "description": "since_last = what changed since you last looked"},
         "query": {**_S, "description": "words to search for (view=search)"},
         "task": {**_S, "description": "task title or id, if more than one"}}, ["view"]),
    _fn("show_error", "The latest error of a Hermes task in full: message, the tool call that failed, what came before "
        "and after.", {"task": {**_S, "description": "task title or id"}}, []),
    _fn("show_diff", "What Hermes changed in a file.", {"path": _S, "task": _S}, ["path"]),
    _fn("answer_approval", "Answer Hermes's request for permission, with the user's decision.",
        {"task": {**_S, "description": "task title or id"}, "approve": {"type": "boolean"}}, ["task", "approve"]),
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}

from ..fasttools import FAST_TOOLS, READ_LOG  # noqa: E402
QUICK_TOOLS = FAST_TOOLS + [READ_LOG]
