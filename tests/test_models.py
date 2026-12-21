"""Model management (list / pull / import / remove / load) and per-task Hermes model + effort."""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from voice_assistant.models.manager import ModelError, OllamaModels, RemoteModels, valid_name
from voice_assistant.tasks.desk import ToolDesk, effort_from_text

from fake_hermes import FakeHermes

KEY = "test-key"


class FakeOllamaModels:
    """Mimics the Ollama model-management endpoints."""

    def __init__(self):
        self.models = {"qwen-small:4b": 3_300_000_000}
        self.blobs: dict[str, bytes] = {}
        self.loaded: dict[str, object] = {}
        self.log: list[str] = []
        self.chats: list[dict] = []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(n) if n else b""

            def _stream(self, events):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for e in events:
                    self.wfile.write((json.dumps(e) + "\n").encode())
                    self.wfile.flush()

            def do_GET(self):
                if self.path == "/api/tags":
                    self._json({"models": [{"name": n, "size": s, "details": {"parameter_size": "4B"}}
                                           for n, s in fake.models.items()]})
                elif self.path == "/api/ps":
                    self._json({"models": [{"name": n, "size": 1000, "context_length": 65536, "expires_at": "2319-01-01T00:00:00Z" if k == -1
                                            else "2026-12-17T18:00:00Z"} for n, k in fake.loaded.items()]})
                else:
                    self._json({"error": "not found"}, 404)

            def do_HEAD(self):
                digest = self.path.rsplit("/", 1)[-1]
                self.send_response(200 if digest in fake.blobs else 404)
                self.end_headers()

            def do_POST(self):
                if self.path.startswith("/api/blobs/"):
                    digest = self.path.rsplit("/", 1)[-1]
                    data = self._body()
                    if "sha256:" + hashlib.sha256(data).hexdigest() != digest:
                        return self._json({"error": "digest mismatch"}, 400)
                    fake.blobs[digest] = data
                    self.send_response(201); self.send_header("Content-Length", "0"); self.end_headers()
                    return
                body = json.loads(self._body() or b"{}")
                if self.path == "/api/show":
                    return self._json({"parameters": "num_ctx 65536\nstop <|im_end|>" if "hermes" in body["model"]
                                       else "stop <|im_end|>"})
                if self.path == "/api/chat":
                    fake.chats.append(body)
                    last = body["messages"][-1]["content"]
                    return self._stream([{"message": {"content": "You said: "}}, {"message": {"content": last}},
                                         {"done": True}])
                if self.path == "/api/pull":
                    fake.log.append(f"pull {body['model']}")
                    if body["model"].startswith("missing"):
                        return self._stream([{"error": "pull model manifest: file does not exist"}])
                    fake.models[body["model"]] = 5_000_000_000
                    self._stream([{"status": "pulling manifest"},
                                  {"status": "downloading", "total": 100, "completed": 40},
                                  {"status": "downloading", "total": 100, "completed": 100}, {"status": "success"}])
                elif self.path == "/api/create":
                    digest = list(body["files"].values())[0]
                    if digest not in fake.blobs:
                        return self._stream([{"error": "blob not found"}])
                    fake.models[body["model"]] = len(fake.blobs[digest])
                    fake.log.append(f"create {body['model']}")
                    self._stream([{"status": "parsing GGUF"}, {"status": "success"}])
                elif self.path == "/api/generate":
                    k = body.get("keep_alive")
                    if k == 0:
                        fake.loaded.pop(body["model"], None)
                    else:
                        fake.loaded[body["model"]] = k
                    self._json({"done": True})
                else:
                    self._json({"error": "not found"}, 404)

            def do_DELETE(self):
                body = json.loads(self._body() or b"{}")
                if body.get("model") not in fake.models:
                    return self._json({"error": f"model '{body.get('model')}' not found"}, 404)
                del fake.models[body["model"]]
                fake.log.append(f"delete {body['model']}")
                self._json({})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def ollama():
    f = FakeOllamaModels()
    yield f
    f.close()


def check_source(src, ollama, tmp_path):
    info = src.info()
    assert [m.name for m in info.models] == ["qwen-small:4b"] and info.total_ram_gb > 0
    seen = []
    src.pull("qwen3:8b", lambda s, f: seen.append((s, f)))
    assert "qwen3:8b" in ollama.models and any(f == 1.0 for _, f in seen if f is not None)
    with pytest.raises(ModelError, match="does not exist"):
        src.pull("missing-model:1b")
    gguf = tmp_path / "My Model.gguf"
    gguf.write_bytes(b"GGUF" + bytes(range(256)) * 400)
    src.import_file(gguf, "my-model")
    assert ollama.models["my-model"] == gguf.stat().st_size
    src.load("my-model", -1)
    assert next(m for m in src.info().models if m.name == "my-model").pinned
    src.unload("my-model")
    assert "my-model" not in ollama.loaded
    src.remove("my-model")
    assert "my-model" not in ollama.models
    with pytest.raises(ModelError, match="not found"):
        src.remove("my-model")


def test_local_models_list_pull_import_load_remove(ollama, tmp_path):
    check_source(OllamaModels(ollama.url), ollama, tmp_path)


def test_names_and_files_are_checked(ollama, tmp_path):
    src = OllamaModels(ollama.url)
    assert valid_name("qwen3:8b") and valid_name("huihui_ai/qwen3.5-abliterated:4b")
    assert not valid_name("../etc") and not valid_name("a b") and not valid_name("")
    with pytest.raises(ModelError, match="valid model name"):
        src.pull("bad name")
    txt = tmp_path / "notes.txt"
    txt.write_text("x")
    with pytest.raises(ModelError, match="gguf"):
        src.import_file(txt, "notes")


@pytest.fixture
def hermes_log(tmp_path):
    p = tmp_path / "agent.log"
    p.write_text("old line\n", encoding="utf-8")
    return p


@pytest.fixture
def service(ollama, hermes_log):
    from aiohttp import web
    from voice_assistant.models.service import make_app
    loop = asyncio.new_event_loop()
    started = threading.Event()
    box = {}

    def run():
        asyncio.set_event_loop(loop)
        runner = web.AppRunner(make_app(OllamaModels(ollama.url), KEY, hermes_log=hermes_log))
        loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, "127.0.0.1", 0)
        loop.run_until_complete(site.start())
        box["port"] = site._server.sockets[0].getsockname()[1]
        box["runner"] = runner
        started.set()
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    started.wait(5)
    yield f"http://127.0.0.1:{box['port']}"
    asyncio.run_coroutine_threadsafe(box["runner"].cleanup(), loop).result(5)
    loop.call_soon_threadsafe(loop.stop)


def test_remote_models_through_the_service(service, ollama, tmp_path):
    check_source(RemoteModels(service, KEY), ollama, tmp_path)


def test_service_refuses_a_wrong_key(service, ollama):
    with pytest.raises(ModelError, match="bad key"):
        RemoteModels(service, "wrong").info()
    with pytest.raises(ModelError):
        RemoteModels(service, "wrong").remove("qwen-small:4b")
    assert "qwen-small:4b" in ollama.models


def test_effort_comes_only_from_the_users_words():
    assert effort_from_text("build it on high effort") == "high"
    assert effort_from_text("do this with max effort please") == "xhigh"
    assert effort_from_text("quick one, low effort") == "low"
    assert effort_from_text("no thinking, just write the file") == "none"
    assert effort_from_text("set the effort to medium") == "medium"
    assert effort_from_text("write a script that backs up my notes") == ""
    assert effort_from_text("this is a high priority") == ""


def test_tasks_carry_the_default_model_and_effort_and_a_per_task_override():
    from test_tasks import brief, wait
    from voice_assistant.tasks.coordinator import TaskCoordinator
    from voice_assistant.tasks.worker import HermesWorker
    defaults = {"model": "qwen36-35b-hermes", "effort": "low"}
    with FakeHermes(key=KEY) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief, defaults=lambda: defaults)
        desk = ToolDesk(c)
        desk("delegate_task", {"request": "write hello.py"}, "have hermes write hello.py")
        assert wait(lambda: len(fh.runs) == 1)
        body = list(fh.runs.values())[0].body
        assert body["model"] == "qwen36-35b-hermes"
        assert body["model_options"] == {"reasoning": {"effort": "low"}}
        desk("delegate_task", {"request": "refactor the parser"}, "refactor the parser on high effort")
        assert wait(lambda: len(fh.runs) == 2)
        assert list(fh.runs.values())[1].body["model_options"] == {"reasoning": {"effort": "high"}}
        desk("delegate_task", {"request": "rename a file"}, "rename it, no thinking needed")
        assert wait(lambda: len(fh.runs) == 3)
        assert list(fh.runs.values())[2].body["model_options"] == {"reasoning": {"enabled": False}}
        defaults.update(model="", effort="")
        desk("delegate_task", {"request": "list files"}, "list the files")
        assert wait(lambda: len(fh.runs) == 4)
        b = list(fh.runs.values())[3].body
        assert "model" not in b and "model_options" not in b       # Hermes's own defaults


def test_models_window_and_settings_fields(qtbot, ollama, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from voice_assistant.config import Settings
    from voice_assistant.ui.models_dialog import ModelsDialog
    from voice_assistant.ui.settings_dialog import SettingsDialog
    dlg = ModelsDialog([OllamaModels(ollama.url, "fake laptop")], lambda: {"qwen-small:4b"})
    qtbot.addWidget(dlg)
    page = dlg.pages[0]
    qtbot.waitUntil(lambda: page.list.count() == 1, timeout=5000)
    assert "in use" in page.list.item(0).text()
    # removing asks first; saying no keeps the model
    page.list.setCurrentRow(0)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    page._remove()
    assert "qwen-small:4b" in ollama.models
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    page._remove()
    qtbot.waitUntil(lambda: "qwen-small:4b" not in ollama.models and not page.busy, timeout=5000)

    s = Settings()
    s.worker.hermes_effort = "low"
    sd = SettingsDialog(s, [], model_lister=lambda: ["chat:4b"], hermes_model_lister=lambda: ["big-35b"],
                        open_models=lambda: None)
    qtbot.addWidget(sd)
    assert sd.hermes_effort.currentData() == "low"
    sd.hermes_model.setCurrentText("big-35b")
    sd.hermes_effort.setCurrentIndex(sd.hermes_effort.findData("none"))
    out = sd.result_settings()
    assert out.worker.hermes_model == "big-35b" and out.worker.hermes_effort == "none"


def test_a_promised_hand_off_without_a_tool_call_starts_the_task():
    """The chat model said "I'll get Hermes going" but called no tool: the app starts it itself, only
    when the user's words asked for Hermes work (or said yes to an offer of it)."""
    from test_tasks import brief, wait
    from voice_assistant.tasks.coordinator import TaskCoordinator
    from voice_assistant.tasks.worker import HermesWorker
    ctx = {"text": ""}
    with FakeHermes(key=KEY) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        desk = ToolDesk(c, lambda: ctx["text"])
        # chit-chat that sounds like a promise but asked for nothing: no task
        assert desk.kept_promise("I'll get Hermes on that whenever you like.", "what can Hermes do?") is None
        assert not fh.runs
        # a plain request for Hermes work, promised but not called: it starts
        ctx["text"] = "User: Tell Hermes to run a web search on Saddam Hussein and report back."
        out = desk.kept_promise("I'll get Hermes going right now. He'll research it.",
                                "Tell Hermes to run a web search on Saddam Hussein and report back.")
        assert out and "Started" in out
        assert wait(lambda: len(fh.runs) == 1)
        assert "Saddam Hussein" in list(c.tasks.values())[0].request
        # while it runs, another empty promise doesn't start a second one
        desk.kept_promise("I'll get Hermes going.", "you need to run it now")
        time.sleep(0.3)
        assert len(fh.runs) == 1


def test_yes_to_an_offer_and_run_it_now_start_the_earlier_request():
    from test_tasks import brief, wait
    from voice_assistant.tasks.coordinator import TaskCoordinator
    from voice_assistant.tasks.worker import HermesWorker
    ctx = {"text": "User: Tell Hermes to tell me everything he knows about Saddam Hussein.\n"
                   "Assistant: Want me to get him to run a web search on Saddam Hussein?\nUser: Yes."}
    with FakeHermes(key=KEY) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        desk = ToolDesk(c, lambda: ctx["text"])
        assert "Started" in desk.kept_promise("Great, I'll hand it to Hermes now.", "Yes.")
        assert wait(lambda: len(fh.runs) == 1)
        assert "Saddam Hussein" in list(c.tasks.values())[0].request


def test_a_plain_request_starts_even_when_the_reply_just_claims_it_is_running():
    from test_tasks import brief, wait
    from voice_assistant.tasks.coordinator import TaskCoordinator
    from voice_assistant.tasks.worker import HermesWorker
    with FakeHermes(key=KEY) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        desk = ToolDesk(c, lambda: "")
        # the reply asks a question back instead: nothing starts
        assert desk.kept_promise("Sure, what should the search focus on?", "Tell Hermes to research Iraq.") is None
        assert not fh.runs
        assert "Started" in desk.kept_promise("Sure thing - Hermes is now running a web search on it.",
                                              "Tell Hermes to research Iraq.")
        assert wait(lambda: len(fh.runs) == 1)


def test_models_too_small_for_hermes_are_flagged(ollama):
    ollama.models["qwen36-35b-hermes"] = 22_000_000_000
    info = {m.name: m for m in OllamaModels(ollama.url).info().models}
    assert info["qwen36-35b-hermes"].ctx == 65536 and info["qwen36-35b-hermes"].hermes_ready
    assert info["qwen-small:4b"].ctx == 0 and not info["qwen-small:4b"].hermes_ready


def test_questions_for_hermes_never_start_a_task():
    from voice_assistant.tasks.desk import wants_hermes_work as w
    for q in ["Can you ask Hermes where the stuff is?", "Ask Hermes where the files are on my computer.",
              "ask him what he found", "what can Hermes do?", "I wanted to know where it is on my computer."]:
        assert not w(q), q
    for job in ["Tell Hermes to run a web search on Saddam Hussein.", "It's okay, send that task to Hermes.",
                "Start the task.", "ask Hermes to research Iraq", "have him search for the best laptop",
                "Tell Hermes to tell me everything he knows about Saddam Hussein and report back to you."]:
        assert w(job), job


def test_a_run_that_only_wrote_a_note_is_failed_not_finished():
    from test_tasks import brief, wait
    from voice_assistant.tasks.coordinator import TaskCoordinator
    from voice_assistant.tasks.worker import HermesWorker
    with FakeHermes(key=KEY) as fh:
        fh.script = lambda run: iter([
            {"event": "message.delta", "delta": "NOTE: Running web searches - because I need sources.\n"},
            {"event": "run.completed", "output": "NOTE: Running web searches - because I need sources."}])
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief, defaults=lambda: {"work_dir": r"C:\\Users\\me\\hermes-work"})
        t = c.delegate("research Iraq", False)
        assert wait(lambda: t.state in ("completed", "failed"))
        assert t.state == "failed" and "without doing any work" in t.events[-1].text
        note = c.idle_note()
        assert "no files" in note and "hermes-work" in note


def test_service_streams_hermes_log_activity_and_direct_chat(service, ollama, hermes_log):
    r = RemoteModels(service, KEY)
    off, lines = r.hermes_logs(-1)
    assert lines == ["old line"]
    with open(hermes_log, "a", encoding="utf-8") as f:
        f.write("API call #1 done\npartial")
    off2, lines = r.hermes_logs(off)
    assert lines == ["API call #1 done"]                    # the partial line waits for its end
    with open(hermes_log, "a", encoding="utf-8") as f:
        f.write(" line\n")
    assert r.hermes_logs(off2)[1] == ["partial line"]
    ollama.loaded["qwen-small:4b"] = "5m"
    a = r.activity()
    assert a["loaded"][0]["name"] == "qwen-small:4b" and a["loaded"][0]["context"] == 65536
    got = []
    reply = r.chat("qwen-small:4b", [{"role": "user", "content": "hi there"}], got.append)
    assert reply == "You said: hi there" and "".join(got) == reply
    with pytest.raises(ModelError, match="bad key"):
        RemoteModels(service, "wrong").hermes_logs(-1)


def test_direct_agent_mode_sends_exact_words_and_keeps_the_conversation():
    from voice_assistant.direct import DirectChat
    from voice_assistant.tasks.worker import HermesWorker

    def reply(run):
        yield {"event": "tool.started", "tool": "web_search", "preview": "saddam hussein"}
        yield {"event": "message.delta", "delta": "Answer to: " + run.body["input"]}
        yield {"event": "run.completed", "output": "Answer to: " + run.body["input"]}
    events = []
    with FakeHermes(key=KEY, script=reply) as fh:
        worker = HermesWorker(fh.url, KEY)
        d = DirectChat(lambda: worker, lambda: None, lambda: {"model": "qwen36-35b-hermes", "effort": ""}, events.append)
        assert d.send("who was Saddam Hussein?") is None
        assert wait_for(lambda: not d.busy)
        assert d.send("and when did he die?") is None
        assert wait_for(lambda: not d.busy)
        bodies = [r.body for r in fh.runs.values()]
        assert bodies[0]["input"] == "who was Saddam Hussein?" and "instructions" not in bodies[0]
        assert bodies[1]["conversation_history"] == [
            {"role": "user", "content": "who was Saddam Hussein?"},
            {"role": "assistant", "content": "Answer to: who was Saddam Hussein?"}]
        assert bodies[1]["model"] == "qwen36-35b-hermes"
        assert any(e["kind"] == "tool" and "web_search" in e["text"] for e in events)
        d.new_chat()
        assert d.history == []


def test_direct_model_mode_uses_a_hermes_ready_model(service, ollama):
    from voice_assistant.direct import DirectChat
    ollama.models["qwen36-35b-hermes"] = 22_000_000_000
    events = []
    d = DirectChat(lambda: None, lambda: RemoteModels(service, KEY), lambda: {"model": "qwen-small:4b"}, events.append)
    d.set_mode("model")
    assert d.send("hello big model") is None
    assert wait_for(lambda: not d.busy)
    assert ollama.chats[-1]["model"] == "qwen36-35b-hermes"   # the picked one isn't set up for Hermes
    assert d.history[-1] == {"role": "assistant", "content": "You said: hello big model"}


def test_log_hub_keeps_channels_and_saves_named_files(tmp_path):
    import logging
    from voice_assistant import logs
    hub = logs.LogHub().install()
    got = []
    hub.subscribe(lambda ch, e: got.append(ch))
    logging.getLogger("voice_assistant.x").warning("something happened")
    logs.prompt("chat model", "qwen", {"messages": [{"role": "user", "content": "hi"}]})
    assert any("something happened" in e["text"] for e in hub.recent("assistant"))
    assert '"content": "hi"' in hub.recent("prompts")[-1]["text"]
    for i in range(1100):
        hub.add("hermes", f"line {i}")
    path = hub.save("hermes", tmp_path)
    assert path.name == "hermes_log.txt"
    text = path.read_text(encoding="utf-8").splitlines()
    assert len(text) == 1000 and text[-1].endswith("line 1099")
    assert hub.save("prompts", tmp_path).name == "rawprompt_log.txt"
    assert {"assistant", "prompts", "hermes"} <= set(got)


def wait_for(cond, t=5.0):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_assistant_tool_names_never_reach_hermes_and_start_now_finds_the_request():
    from voice_assistant.tasks.coordinator import Brief, scrub_brief, scrub_tool_talk
    b = scrub_brief(Brief(title="Hello file",
                          objective="Create hello_world.txt on the desktop, using the delegate_task function to start the task now.",
                          constraints=["Use delegate_task function to start the task.", "Content must be exactly hello world."],
                          deliverables=["hello_world.txt on the desktop", "Task started via delegate_task function"]))
    text = b.prompt()
    assert "delegate_task" not in text and "function" not in text
    assert b.objective == "Create hello_world.txt on the desktop."
    assert b.constraints == ["Content must be exactly hello world."]
    talk = "User: Create a text file that says hello world\nAssistant: I'll use the `delegate_task` function.\nUser: Start the task now."
    assert "delegate_task" not in scrub_tool_talk(talk) and "User: Start the task now." in scrub_tool_talk(talk)

    from voice_assistant.tasks.desk import ToolDesk
    desk = ToolDesk.__new__(ToolDesk)
    desk.context_fn = lambda: talk
    assert desk._request_from("Start the task now.") == "Create a text file that says hello world (Start the task now.)"
