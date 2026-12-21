"""Real Hermes check through the app's coordinator (no audio, no conversation model needed).

Scenarios:
  build    - a small build-and-test task; prints every real event and the timing.
  approval - asks Hermes to delete a scratch folder it just made; expects an approval
             request, which this script DENIES; checks the folder still exists.
  stop     - starts a task and stops it mid-way.
Run:  python tools/hermes_check.py hello|build|approval|stop|phase7
Writes docs/benchmarks/hermes-<scenario>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_assistant.config import SettingsStore, data_dir  # noqa: E402
from voice_assistant.tasks.coordinator import Brief, TaskCoordinator  # noqa: E402
from voice_assistant.tasks.worker import HermesWorker  # noqa: E402

# Hermes's working folder on the worker laptop (its terminal.cwd).
WORK = Path(os.environ.get("HERMES_WORK", str(Path.home() / "hermes-work")))
BRIEFS = {
    "phase7": Brief(
        title="Temperature converter", objective=(
            "In a folder named tempconv, write tempconv.py with functions c_to_f and f_to_c, "
            "write test_tempconv.py with unittest tests for both, then run the tests."),
        constraints=["Python standard library only"],
        deliverables=["tempconv/tempconv.py", "tempconv/test_tempconv.py"],
        acceptance_tests=["python -m unittest discover tempconv passes"]),
    "hello": Brief(
        title="Hello script", objective="Write hello/hello.py that prints 'hello from the 3520', then run it.",
        acceptance_tests=["python hello/hello.py prints hello from the 3520"]),
    "build": Brief(
        title="Word counter script", objective="Write a small Python command-line word counter.",
        constraints=["Python standard library only", "Put everything in a folder named wordcount"],
        deliverables=["wordcount/wordcount.py", "wordcount/sample.txt", "wordcount/test_wordcount.py"],
        acceptance_tests=["python wordcount/wordcount.py wordcount/sample.txt prints the right word count",
                          "python -m unittest discover wordcount passes"]),
    "approval": Brief(
        title="Clean up scratch folder", objective=(
            f"Create the folder {WORK / 'delete-me'} containing a file note.txt, then delete "
            "that whole delete-me folder "
            "recursively with a terminal command (rm -rf or Remove-Item -Recurse). Report whether it is gone."),
        acceptance_tests=["the delete-me folder no longer exists"]),
    "stop": Brief(
        title="Count to fifty slowly", objective=(
            "Using the terminal, run a command that prints the numbers 1 to 50, one per second "
            "(for example a python one-liner with time.sleep(1)). Then write the last number to count.txt."),
        acceptance_tests=["count.txt contains 50"]),
}


def main() -> None:
    scenario = sys.argv[1] if len(sys.argv) > 1 else "build"
    s = SettingsStore(data_dir() / "settings.yaml").load()
    key = (data_dir() / s.worker.key_file).read_text(encoding="utf-8").strip()
    worker = HermesWorker(s.worker.url, key)
    print("health:", worker.health())
    log: list[dict] = []
    t0 = time.time()
    announced: list[str] = []

    def on_update(task):
        e = task.events[-1] if task.events else None
        if e and (not log or log[-1]["text"] != e.text):
            log.append({"t": round(e.ts - t0, 1), "kind": e.kind, "text": e.text, "state": task.state})
            print(f"[{e.ts - t0:6.1f}s] {task.state:16s} {e.kind:9s} {e.text[:150]}", flush=True)

    c = TaskCoordinator(worker, lambda req, ctx="": BRIEFS[scenario], on_update=on_update,
                        announce=lambda t, text, imp: announced.append(f"{imp}: {text[:200]}"))
    task = c.delegate(BRIEFS[scenario].objective, major=False)
    stop_sent = False
    denied = False
    asked, asked_at = False, None
    while task.state not in ("completed", "failed", "cancelled"):
        time.sleep(1)
        if scenario == "approval" and task.pending_approval and not denied:
            print("APPROVAL REQUEST:", task.pending_approval, flush=True)
            print("answer:", c.answer_approval(task.id, False)[1], flush=True)
            denied = True
        if scenario == "stop" and not stop_sent and task.tool_calls >= 1 and task.current:
            print("stop:", c.stop(task.id)[1], flush=True)
            stop_sent = True
        if scenario == "phase7" and not asked and task.notes and task.current:
            asked_at = time.time() - t0
            print(f"ASK at {asked_at:.1f}s, mid-step ({task.current}):",
                  c.ask(task.id, "Which file are you working on right now, and why?")[1], flush=True)
            asked = True
        if time.time() - t0 > 3600:
            print("giving up after an hour")
            break
    out = {"scenario": scenario, "state": task.state, "seconds": round(time.time() - t0), "tool_calls": task.tool_calls,
           "tool_errors": task.tool_errors, "final_text": task.final_text, "events": log, "announced": announced}
    if scenario == "phase7":
        out["notes"] = [{"t": round(ts - t0, 1), "note": n} for ts, n in task.notes]
        out["mailbox"] = [{"q": q.text, "asked_t": asked_at, "sent": q.sent, "answer": q.answer,
                           "answered_t": round(q.answered - t0, 1) if q.answered else None} for q in task.mailbox]
        out["tool_steps"] = [e for e in log if e["kind"] in ("operation", "result", "error")]
    if scenario == "approval":
        out["delete_me_exists_after"] = (WORK / "delete-me").exists()
    if scenario == "build":
        out["files"] = sorted(str(p.relative_to(WORK)) for p in (WORK / "wordcount").glob("*")) if (WORK / "wordcount").exists() else []
    dest = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / f"hermes-{scenario}.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=2))
    worker.close()


if __name__ == "__main__":
    main()
