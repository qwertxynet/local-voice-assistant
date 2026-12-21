"""Fast tools (no Hermes), remote tools on the worker laptop, routing, and the live task journal."""
import asyncio
import threading
import time

import pytest

from fake_hermes import FakeHermes
from voice_assistant.fasttools import FAST_NAMES, FastTools, redact
from voice_assistant.memory.store import MemoryStore
from voice_assistant.models.manager import ModelError, OllamaModels, RemoteModels
from voice_assistant.tasks.coordinator import Brief, TaskCoordinator
from voice_assistant.tasks.desk import ToolDesk, says_yes
from voice_assistant.tasks.fastdesk import FastDesk, simple_request, which_computer
from voice_assistant.tasks.worker import HermesWorker

KEY = "test-key-" + "x" * 24


def wait(cond, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def brief(request, context=""):
    return Brief(title=request[:30], objective=request, acceptance_tests=["it works"], plan_summary="Do it.")


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "home"
    for d in ("Desktop", "Documents", ".ssh", "AppData", "data", "hermes-work"):
        (h / d).mkdir(parents=True)
    (h / ".ssh" / "id_rsa").write_text("private")
    (h / "Desktop" / "api_key.txt").write_text("k")
    return h


# ---- folder rules and tools --------------------------------------------------------------------
def test_fast_tools_stay_inside_the_home_folder_and_off_private_places(home):
    f = FastTools(home=home, data_dir=home / "data", label="test")
    for bad in (".ssh/id_rsa", "../outside.txt", "data/k.txt", "AppData/x.txt", "Desktop/api_key.txt",
                "~/../escape.txt", str(home.parent / "x.txt")):
        r = f.run("read_file", {"path": bad})
        assert not r["ok"] and r.get("refused"), bad
        assert not f.run("write_file", {"path": bad, "content": "x"})["ok"], bad
    names = [i["name"] for i in f.run("list_dir", {"path": "~"})["items"]]
    assert "Desktop/" in names and "data/" not in names and ".ssh/" not in names
    assert not f.run("find_files", {"pattern": "id_rsa"})["matches"]


def test_new_files_are_made_but_changes_need_a_yes(home):
    f = FastTools(home=home, data_dir=home / "data", label="test")
    r = f.run("write_file", {"path": "Desktop/hello.txt", "content": "Hello World"})
    assert r["ok"] and r["created"] and r["verified"]
    assert (home / "Desktop" / "hello.txt").read_text() == "Hello World"
    r = f.run("write_file", {"path": "Desktop/hello.txt", "content": "changed"})
    assert not r["ok"] and r["needs_confirm"]
    assert (home / "Desktop" / "hello.txt").read_text() == "Hello World"
    r = f.run("edit_file", {"path": "Desktop/hello.txt", "old_text": "World", "new_text": "there"})
    assert r["needs_confirm"] and "+Hello there" in r["diff"]
    assert f.run("edit_file", {"path": "Desktop/hello.txt", "old_text": "World", "new_text": "there",
                               "confirm": True})["ok"]
    assert (home / "Desktop" / "hello.txt").read_text() == "Hello there"
    assert "delete_file" not in FAST_NAMES and not hasattr(f, "t_delete")


def test_apps_only_from_the_list_and_secrets_redacted(home):
    f = FastTools(home=home, data_dir=home / "data", label="test")
    assert "approved list" in f.run("open_app", {"app": "regedit"})["error"]
    assert f.run("open_app", {"app": "browser", "url": "file:///etc/passwd"})["refused"]
    (home / "Documents" / "notes.txt").write_text("db password=hunter2secret and sk-abcdefghijklmnop12345")
    text = f.run("read_file", {"path": "Documents/notes.txt"})["text"]
    assert "hunter2secret" not in text and "sk-abcdefghijklmnop12345" not in text
    assert "[redacted" in redact("Authorization: Bearer abcdefghijklmnopqrstuvwxyz")


# ---- the worker laptop's service ------------------------------------------------------------------
@pytest.fixture
def tool_service(home):
    from aiohttp import web
    from voice_assistant.models.service import make_app
    loop = asyncio.new_event_loop()
    started, box = threading.Event(), {}

    def run():
        asyncio.set_event_loop(loop)
        app = make_app(OllamaModels("http://127.0.0.1:9"), KEY,
                       tools=FastTools(home=home, data_dir=home / "data", label="the other laptop (3520)"))
        runner = web.AppRunner(app)
        loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, "127.0.0.1", 0)
        loop.run_until_complete(site.start())
        box["port"], box["runner"] = site._server.sockets[0].getsockname()[1], runner
        started.set()
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    started.wait(5)
    yield f"http://127.0.0.1:{box['port']}"
    asyncio.run_coroutine_threadsafe(box["runner"].cleanup(), loop).result(5)
    loop.call_soon_threadsafe(loop.stop)


def test_remote_tools_need_the_key_and_keep_the_folder_rules(tool_service, home):
    r = RemoteModels(tool_service, KEY)
    out = r.tool("write_file", {"path": "Desktop/hello_world.txt", "content": "Hello World"})
    assert out["ok"] and out["computer"] == "the other laptop (3520)"
    assert (home / "Desktop" / "hello_world.txt").read_text() == "Hello World"
    assert not r.tool("read_file", {"path": ".ssh/id_rsa"})["ok"]
    with pytest.raises(ModelError, match="Unknown tool|404"):
        r.tool("run_shell", {"command": "whoami"})
    with pytest.raises(ModelError, match="bad key"):
        RemoteModels(tool_service, "wrong").tool("list_dir", {"path": "~"})


def test_fast_desk_runs_on_the_right_laptop_and_guards_overwrites(tool_service, home, tmp_path):
    local_home = tmp_path / "local"
    (local_home / "Desktop").mkdir(parents=True)
    busy = set()
    log = []
    desk = FastDesk(FastTools(home=local_home, label="this laptop (3591)"), lambda: RemoteModels(tool_service, KEY),
                    says_yes, busy_files=lambda: busy, on_action=lambda n, a, r: log.append((n, r.get("ok"))))
    msg = desk("write_file", {"computer": "other laptop", "path": "Desktop/hi.txt", "content": "hi"}, "make hi.txt there")
    assert "Done on the other laptop (3520): Created" in msg and (home / "Desktop" / "hi.txt").exists()
    assert not (local_home / "Desktop" / "hi.txt").exists()
    desk("write_file", {"computer": "this laptop", "path": "Desktop/hi.txt", "content": "local"}, "here too")
    assert (local_home / "Desktop" / "hi.txt").read_text() == "local"
    # the model saying confirm=true isn't enough: the user's own words must be a yes
    msg = desk("write_file", {"computer": "other laptop", "path": "Desktop/hi.txt", "content": "new", "confirm": True},
               "write new text into it")
    assert "Not changed yet" in msg and (home / "Desktop" / "hi.txt").read_text() == "hi"
    desk("write_file", {"computer": "other laptop", "path": "Desktop/hi.txt", "content": "new", "confirm": True}, "yes")
    assert (home / "Desktop" / "hi.txt").read_text() == "new"
    # Hermes is working on a file with that name: no clashing write
    busy.add("index.html")
    msg = desk("write_file", {"computer": "other laptop", "path": "hermes-work/site/index.html", "content": "x"}, "do it")
    assert "Hermes is working on" in msg and not (home / "hermes-work" / "site").exists()
    # two real failures in a row: offer Hermes
    desk("read_file", {"computer": "other laptop", "path": "Desktop/missing1.txt"}, "read it")
    msg = desk("read_file", {"computer": "other laptop", "path": "Desktop/missing2.txt"}, "read it")
    assert "two failures in a row" in msg and "delegate_task" in msg
    assert ("write_file", True) in log


def test_simple_requests_are_recognised():
    for t in ("Create a Hello World text file on the other laptop.", "make a file called notes.txt on my desktop",
              "how much memory is free?", "open the calculator", "list the files on my desktop"):
        assert simple_request(t), t
    for t in ("make me a website for my band", "write a script that backs up my notes folder",
              "have Hermes create a text file", "research the history of Baghdad and write a report on it"):
        assert not simple_request(t), t
    assert which_computer("other laptop") == "other" and which_computer("this laptop") == "this"
    assert which_computer("the 3520") == "other" and which_computer(None) == "this"


def test_simple_action_is_kept_away_from_hermes():
    started = []

    class C:
        def delegate(self, *a, **k):
            started.append(a)
    desk = ToolDesk(C(), fast=FastDesk(FastTools(), lambda: None, says_yes))
    msg = desk("delegate_task", {"request": "Create a hello world text file on the other laptop", "major": False},
               "Create a Hello World text file on the other laptop.")
    assert "Not sent to Hermes" in msg and not started


# ---- live journal ----------------------------------------------------------------------------------
def journal_script(run):
    yield {"event": "message.delta", "delta": "NOTE: writing the page - because it's step one\n"}
    yield {"event": "tool.started", "tool": "write_file", "preview": "site/index.html", "tool_call_id": "c1"}
    yield {"event": "tool.completed", "tool": "write_file", "duration": 0.2, "error": False,
           "preview": "wrote 120 bytes", "tool_call_id": "c1"}
    yield {"event": "tool.started", "tool": "terminal", "preview": "python -m pytest site", "tool_call_id": "c2"}
    yield {"event": "tool.completed", "tool": "terminal", "duration": 1.5, "error": True, "tool_call_id": "c2",
           "preview": "ModuleNotFoundError: No module named 'flask' token=supersecret123"}
    while not run.steers:
        time.sleep(0.02)
    yield {"event": "run.steered", "accepted": True}
    yield {"event": "message.delta", "delta": "ACK i1: I'll use the standard library instead of flask\n"}
    yield {"event": "tool.started", "tool": "terminal", "preview": "python -m pytest site", "tool_call_id": "c3"}
    yield {"event": "tool.completed", "tool": "terminal", "duration": 1.0, "error": False, "tool_call_id": "c3",
           "preview": "3 passed"}
    yield {"event": "message.delta", "delta": "Done: the page works and 3 tests pass."}
    yield {"event": "run.completed", "completed": True}


def test_journal_records_files_commands_errors_and_instruction_acks(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    diffs = []

    def files_fn(tool, path):
        diffs.append((tool, path))
        return {"ok": True, "diff": "--- a\n+++ b\n+<h1>Hi</h1>", "path": path}
    with FakeHermes(key=KEY, script=journal_script) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief, store=store, files_fn=files_fn)
        t = c.delegate("a small site", major=False)
        assert wait(lambda: t.tool_errors == 1)
        assert "site/index.html" in c.busy_files() or "index.html" in c.busy_files()
        assert any(e.kind == "first_step" for e in t.events)
        err = c.error_detail(None)
        assert "No module named 'flask'" in err and "python -m pytest site" in err and "supersecret123" not in err
        files, seen = c.journal_view(None, "files")
        assert "write site/index.html" in files and "$ python -m pytest site" in files
        assert wait(lambda: any(e.kind == "diff" for e in t.events))
        assert ("file_diff", "hermes-work/site/index.html") in diffs
        assert "+<h1>Hi</h1>" in c.diff_for(None, "index.html")
        _, msg = c.change(None, "use the standard library instead of flask")
        assert "Don't claim it has acted" in msg
        assert wait(lambda: t.instructions[1].get("acked"))
        kinds = [(e.source, e.meta.get("status")) for e in t.events if e.kind == "instruction"]
        assert kinds[:4] == [("user", "queued"), ("app", "sent"), ("hermes", "received"), ("hermes", "acknowledged")]
        assert wait(lambda: t.state == "completed")
        text, newest = c.journal_view(None, "since_last", since_id=seen or 0)
        assert "3 passed" in text
        again, _ = c.journal_view(None, "since_last", since_id=newest)
        assert "Nothing new" in again
    rows = store.search_task_events("flask")
    assert rows and all("supersecret123" not in r["text"] + r["meta"] for r in store.search_task_events("token"))
    assert any(r["source"] == "user" for r in store.task_events(t.id, limit=100))


def test_status_says_hermes_is_still_reading_its_instructions():
    gate = {"go": False}

    def slow_start(run):
        while not gate["go"]:
            time.sleep(0.02)
        yield {"event": "run.completed", "completed": True}
    with FakeHermes(key=KEY, script=slow_start) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        c.delegate("something", major=False)
        time.sleep(0.3)
        assert "still reading its instructions" in c.status_text()
        assert "Still reading its instructions" in c.journal_view(None)[0]
        gate["go"] = True


def test_old_journal_table_is_upgraded(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE task_events(id INTEGER PRIMARY KEY, task_id TEXT NOT NULL, ts REAL NOT NULL, "
                "kind TEXT NOT NULL, text TEXT NOT NULL)")
    con.execute("INSERT INTO task_events(task_id, ts, kind, text) VALUES ('t1', 1, 'note', 'old row')")
    con.commit()
    con.close()
    s = MemoryStore(db)
    s.add_task_event("t1", "fast", "new row", "qwen", {"tool": "write_file"})
    rows = s.task_events("t1", limit=10)
    assert [r["source"] for r in rows] == ["hermes", "qwen"]


def test_malformed_tool_call_is_retried_once_then_the_file_is_made(tmp_path):
    from fake_ollama import FakeOllama
    from voice_assistant.config import AssistantSettings
    from voice_assistant.llm.conversation import AgentCallbacks, ConversationAgent
    from voice_assistant.tasks.tools import QUICK_TOOLS, TOOL_RULES
    home = tmp_path / "h"
    (home / "Desktop").mkdir(parents=True)
    calls = []

    def reply(body):
        calls.append(body.get("think"))
        if body["messages"][-1]["role"] == "tool":
            return "Done, it's on the desktop."
        if len(calls) == 1:   # what Ollama does when the small model writes a broken tool call
            return {"http_error": 500, "error": "qwen3.5 tool call parsing failed"}
        return {"tool_calls": [{"function": {"name": "write_file", "arguments": {
            "computer": "this laptop", "path": "Desktop/hello_world.txt", "content": "Hello World"}}}]}
    fast = FastDesk(FastTools(home=home, label="this laptop (3591)"), lambda: None, says_yes)
    with FakeOllama(reply, token_delay=0.0, models=("m:4b",)) as fo:
        done, errors = [], []
        agent = ConversationAgent(AssistantSettings(ollama_url=fo.url, model="m:4b"),
                                  AgentCallbacks(on_reply_done=lambda rid, t, m: done.append(t),
                                                 on_error=errors.append),
                                  metrics_path=tmp_path / "m.jsonl", tools=QUICK_TOOLS, tool_handler=fast,
                                  tool_rules=TOOL_RULES)
        agent.submit("Create a Hello World text file here.", speech_end=time.perf_counter())
        assert wait(lambda: done)
        agent.close()
    assert (home / "Desktop" / "hello_world.txt").read_text() == "Hello World"
    assert calls[0] is False and calls[1] is True      # the one retry thinks
    assert calls[2] is False                           # and the next reply is back to fast
    assert not errors and done[0] == "Done, it's on the desktop."


def test_npu_speech_to_text_falls_back_when_unavailable(tmp_path, monkeypatch):
    """Asking for the NPU on a machine without it (or without the model) must still give speech-to-text."""
    import voice_assistant.pipeline as pl
    from voice_assistant.config import Settings
    made = []

    class FakeFW:
        def __init__(self, stt, download_root=None):
            made.append(stt.device)
    import voice_assistant.stt.engine as eng
    monkeypatch.setattr(eng, "FasterWhisperEngine", FakeFW)
    monkeypatch.setattr(pl, "data_dir", lambda: tmp_path)
    s = Settings()
    s.stt.device = "npu"
    pl._default_engine_factory(s)        # no OpenVINO model in tmp_path -> falls back
    assert made == ["auto"]


def test_captions_have_their_own_worker_so_a_final_never_waits_behind_one():
    import numpy as np
    from voice_assistant.stt.engine import SplitEngine, SttResult
    from voice_assistant.stt.streaming import StreamingTranscriber
    order = []

    class Slow:                      # an NPU-speed caption engine
        name = "npu"
        def transcribe(self, audio, *, final):
            order.append(("caption-start", time.perf_counter()))
            time.sleep(0.5)
            return SttResult("partial words", 0.5, 1.0)

    class Fast:
        name = "gpu"
        def transcribe(self, audio, *, final):
            order.append(("final", time.perf_counter()))
            return SttResult("final words", 0.01, 1.0)
    got = []
    st = StreamingTranscriber(SplitEngine(Fast(), Slow()), got.append)
    st.start()
    audio = np.zeros(16000, dtype=np.float32)
    st.submit_partial(1, audio)
    time.sleep(0.05)                 # the caption is now running (0.5 s)
    t0 = time.perf_counter()
    st.submit_final(1, audio, speech_end=t0)
    assert wait(lambda: any(u.final for u in got), 2)
    final = next(u for u in got if u.final)
    assert final.text == "final words" and final.latency_ms < 300     # didn't wait for the 0.5 s caption
    assert wait(lambda: st.idle(), 2)
    assert not any(u.text == "partial words" for u in got)            # late caption for a finished turn: dropped
    st.stop()



def test_background_model_falls_back_to_ollama_without_an_npu(tmp_path):
    from voice_assistant.memory.npu_llm import BackgroundModel, parse_json_reply

    class Ollama:
        def chat_json(self, model, messages, schema, **kw):
            return {"summary": "from ollama", "topic": "t", "facts": []}
    bg = BackgroundModel(tmp_path / "no-such-model", Ollama())
    assert bg.chat_json("m", [{"role": "system", "content": "x"}], {})["summary"] == "from ollama"
    assert bg.last_engine == "m"
    assert parse_json_reply('ok ```json\n{"summary": "a \\"b\\" {c}", "facts": []}\n```')["summary"] == 'a "b" {c}'


def test_simple_computer_actions_think_on_the_first_try_only(tmp_path):
    from fake_ollama import FakeOllama
    from voice_assistant.config import AssistantSettings
    from voice_assistant.llm.conversation import AgentCallbacks, ConversationAgent
    from voice_assistant.tasks.fastdesk import simple_request
    from voice_assistant.tasks.tools import QUICK_TOOLS, TOOL_RULES
    home = tmp_path / "h"
    (home / "Desktop").mkdir(parents=True)
    seen = []

    def reply(body):
        seen.append((body.get("think"), body["messages"][-1]["role"]))
        if body["messages"][-1]["role"] == "tool":
            return "Done."
        if "file" not in body["messages"][-1]["content"]:
            return "Paris."
        return {"tool_calls": [{"function": {"name": "write_file", "arguments": {
            "computer": "this laptop", "path": "Desktop/a.txt", "content": "Hello World"}}}]}
    fast = FastDesk(FastTools(home=home, label="this laptop (3591)"), lambda: None, says_yes)
    with FakeOllama(reply, token_delay=0.0, models=("m:4b",)) as fo:
        done = []
        agent = ConversationAgent(AssistantSettings(ollama_url=fo.url, model="m:4b"),
                                  AgentCallbacks(on_reply_done=lambda rid, t, m: done.append(t)),
                                  metrics_path=tmp_path / "m.jsonl", tools=QUICK_TOOLS, tool_handler=fast,
                                  tool_rules=TOOL_RULES, think_first=simple_request)
        agent.submit("Create a Hello World text file called a.txt on this laptop.", speech_end=time.perf_counter())
        assert wait(lambda: len(done) == 1)
        agent.submit("What is the capital of France?", speech_end=time.perf_counter())
        assert wait(lambda: len(done) == 2)
        agent.close()
    assert (home / "Desktop" / "a.txt").read_text() == "Hello World"
    assert seen[0] == (True, "user")     # the action itself thinks
    assert seen[1] == (False, "tool")    # the reply after it doesn't
    assert seen[2] == (False, "user")    # an ordinary question doesn't


def test_hermes_log_fills_in_error_output_and_steer_delivery():
    """Hermes's run stream has no tool results; its log does. Real lines from a run on 2026-12-18."""
    from voice_assistant.tasks.coordinator import Task, TaskCoordinator, TaskEvent
    from voice_assistant.tasks.brief import Brief
    co = TaskCoordinator(None, lambda r, c: None)
    t = Task(id="abc123", request="r", brief=Brief(title="Bench", objective="o"), major=False)
    t.run_id = "run_42e5b024951f4ca89828fee82b0f7327"
    t.instructions[1] = {"n": 1, "text": "add step two", "sent": 1.0, "received": 2.0, "acked": 0.0}
    co.tasks[t.id] = t
    co._event(t, "error", "terminal failed in 0.0s", "hermes", {"tool": "terminal", "error": True, "result": "",
                                                                "args": 'cmd /c "type C:\\no_such_folder\\missing.txt"'})
    co.on_hermes_log("2026-12-18 03:18:10,184 INFO [run_42e5b024951f4ca89828fee82b0f7327] run_agent: Delivered /steer "
                     "to agent after tool batch (73 chars) as new user message: INSTRUCTION i1: add step two")
    co.on_hermes_log('2026-12-18 03:19:41,382 WARNING [run_42e5b024951f4ca89828fee82b0f7327] agent.tool_executor: Tool '
                     'terminal returned error (0.58s): {"output": "The system cannot find the path specified.", '
                     '"exit_code": 1, "error": null}')
    co.on_hermes_log("2026-12-18 03:19:41 WARNING [run_ffff] agent.tool_executor: Tool terminal returned error "
                     '(1s): {"output": "someone else"}')          # another run: ignored
    detail = co.error_detail("abc123")
    assert "The system cannot find the path specified." in detail and "someone else" not in detail
    assert t.instructions[1].get("delivered")
    assert any(e.meta.get("status") == "delivered" and "not yet acknowledged" in e.text for e in t.events)


def test_hermes_log_on_this_laptop_is_followed(tmp_path):
    import time as _t
    from voice_assistant.logs import LogHub
    log_file = tmp_path / "agent.log"
    log_file.write_text("old line before start\n", encoding="utf-8")
    hub = LogHub()
    seen = []
    hub.subscribe(lambda ch, lines: seen.extend(l["text"] for l in lines if ch == "hermes"))
    hub.start_polling(lambda: None, None, hermes_every=0.05, models_every=60, local_hermes_log=log_file)
    try:
        _t.sleep(0.2)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write("2026 INFO [run_abc123] agent.tool_executor: Tool terminal returned error (1.2s): {}\nhalf")
        end = _t.time() + 3
        while _t.time() < end and not seen:
            _t.sleep(0.05)
    finally:
        hub.stop()
    assert seen == ["3591 │ 2026 INFO [run_abc123] agent.tool_executor: Tool terminal returned error (1.2s): {}"]
