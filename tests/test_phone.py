"""Phone app: pairing, access rules, the WebSocket, phone audio in/out, and the window wiring."""
from __future__ import annotations

import asyncio
import logging
import json
import threading
import time

import numpy as np
import pytest

aiohttp = pytest.importorskip("aiohttp")

from voice_assistant.audio.output import VirtualSink  # noqa: E402
from voice_assistant.phone.audio import (PhoneSink, PhoneSource, RoutingSink, float_to_pcm16,  # noqa: E402
                                         pcm16_to_float)
from voice_assistant.phone.hub import ID_HEADER, PhoneHub  # noqa: E402
from voice_assistant.phone.pairing import MAX_TRIES, PairingBook  # noqa: E402

ME = "me@example.com"


def wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def hub(tmp_path):
    book = PairingBook(tmp_path / "phones.json")
    got = {"cmds": [], "audio": []}
    h = PhoneHub(book, port=0, owner_lookup=lambda: ME,
                 on_command=lambda cid, m: got["cmds"].append((cid, m)),
                 on_audio=lambda cid, b: got["audio"].append(b),
                 snapshot=lambda: {"conversation": [{"role": "user", "text": "hi"}]})
    assert h.start(), h.error
    h.got = got
    yield h
    h.close()


def url(h, path=""):
    return f"http://127.0.0.1:{h.port}{path}"


def hdrs(login=ME, origin=True, h=None):
    d = {ID_HEADER: login} if login else {}
    if origin and h:
        d["Origin"] = f"http://127.0.0.1:{h.port}"
    return d


def run(coro):
    return asyncio.run(coro)


async def pair(h, code, login=ME):
    async with aiohttp.ClientSession() as s:
        r = await s.post(url(h, "/api/pair"), json={"code": code, "name": "S25"}, headers=hdrs(login))
        return r.status, await r.json()


# -- pairing book ------------------------------------------------------------------------------

def test_pairing_code_is_single_use_expires_and_locks(tmp_path):
    now = [1000.0]
    book = PairingBook(tmp_path / "p.json", clock=lambda: now[0])
    assert book.pair("123456", "x", ME)[0] is None              # no code active
    code = book.new_code()
    token, _ = book.pair(code, "S25", ME)
    assert token and book.check(token).name == "S25"
    assert book.pair(code, "again", ME)[0] is None              # used up
    code = book.new_code()
    now[0] += 301
    assert book.pair(code, "late", ME)[0] is None               # expired
    code = book.new_code()
    wrong = "000000" if code != "000000" else "111111"
    for _ in range(MAX_TRIES):
        book.pair(wrong, "guess", ME)
    assert book.pair(code, "right but too late", ME)[0] is None  # locked after 5 wrong tries
    # only the hash is stored, and it survives a restart
    raw = (tmp_path / "p.json").read_text()
    assert token not in raw
    assert PairingBook(tmp_path / "p.json").check(token) is not None


def test_revoke_removes_the_token(tmp_path):
    book = PairingBook(tmp_path / "p.json")
    token, _ = book.pair(book.new_code(), "S25", ME)
    dev = book.check(token)
    assert book.revoke(dev.id) and book.check(token) is None


# -- server access rules -------------------------------------------------------------------------

def test_page_needs_the_tailscale_identity_of_the_right_account(hub):
    async def go():
        async with aiohttp.ClientSession() as s:
            ok = await s.get(url(hub, "/"), headers=hdrs())
            none = await s.get(url(hub, "/"))
            other = await s.get(url(hub, "/"), headers=hdrs("someone@else.com"))
            trav = await s.get(url(hub, "/..%2Fhub.py"), headers=hdrs())
            return ok.status, await ok.text(), none.status, other.status, trav.status
    ok, body, none, other, trav = run(go())
    assert ok == 200 and "<html" in body.lower()
    assert none == 403 and other == 403 and trav == 404


def test_pairing_over_http_and_websocket_auth(hub):
    code = hub.book.new_code()
    st, bad = run(pair(hub, "999999" if code != "999999" else "888888"))
    assert st == 403 and not bad["ok"] and "Wrong code" in bad["message"]
    st, res = run(pair(hub, code))
    assert st == 200 and res["ok"] and res["token"]

    async def go(token, origin=True):
        async with aiohttp.ClientSession() as s:
            async with s.ws_connect(url(hub, "/ws"), headers=hdrs(origin=origin, h=hub)) as ws:
                await ws.send_json({"type": "auth", "token": token})
                first = await ws.receive_json(timeout=5)
                second = await ws.receive_json(timeout=5) if first.get("ok") else None
                return first, second

    first, hello = run(go(res["token"]))
    assert first["ok"] and first["name"] == "S25"
    assert hello["type"] == "hello" and hello["conversation"][0]["text"] == "hi"
    first, _ = run(go("not-a-token"))
    assert not first["ok"]
    with pytest.raises(aiohttp.WSServerHandshakeError):
        run(go(res["token"], origin=False))       # cross-site page can't open the socket


# -- phone audio endpoints -------------------------------------------------------------------------

def test_pcm_roundtrip_and_source():
    a = np.array([0.0, 0.5, -0.5, 0.999], dtype=np.float32)
    assert np.allclose(pcm16_to_float(float_to_pcm16(a)), a, atol=1e-4)
    src = PhoneSource()
    src.feed(float_to_pcm16(a))
    assert src.read(0.01) is None            # not listening: ignored
    src.start()
    src.feed(float_to_pcm16(a))
    assert np.allclose(src.read(0.1), a, atol=1e-4)
    src.stop()


def test_phone_sink_plays_in_real_time_reports_segments_and_flushes():
    sent, flushed, events = [], [], []
    sink = PhoneSink(send=sent.append, on_flush=lambda: flushed.append(1))
    sink.events.on_start = lambda seg, t: events.append(("start", seg))
    sink.events.on_end = lambda seg, t: events.append(("end", seg))
    sink.start()
    t0 = time.perf_counter()
    sink.enqueue("a", np.full(4800, 0.1, dtype=np.float32))          # 0.2 s
    assert wait(lambda: ("end", "a") in events)
    assert time.perf_counter() - t0 >= 0.15                           # paced like real playback
    assert sum(len(b) for b in sent) // 2 >= 4800 and events[0] == ("start", "a")
    sink.enqueue("b", np.full(24000 * 3, 0.1, dtype=np.float32))
    assert wait(lambda: ("start", "b") in events)
    time.sleep(0.3)
    playing, played = sink.flush()
    assert playing == "b" and 0.1 < played < 1.5 and flushed
    n = len(sent)
    time.sleep(0.2)
    assert len(sent) == n and not sink.busy                           # nothing more goes out
    sink.close()


def test_routing_sink_sends_speech_to_the_device_in_use():
    local, phone_out = VirtualSink(24000, speed=4.0), []
    phone = PhoneSink(send=phone_out.append)
    r = RoutingSink(local, phone)
    starts = []
    r.events.on_start = lambda seg, t: starts.append(seg)      # the speaker sets these once
    r.start()
    r.enqueue("lap", np.full(2400, 0.1, dtype=np.float32))
    assert wait(lambda: "lap" in starts) and local.played and not phone_out
    r.set_route("phone")
    r.enqueue("ph", np.full(2400, 0.1, dtype=np.float32))
    assert wait(lambda: "ph" in starts) and phone_out          # events still reach the speaker
    r.close()


# -- the whole thing: a fake phone driving the real window and voice core -----------------------------

class FakePhone:
    """A phone client: WebSocket in a background loop; records events and audio it receives."""

    def __init__(self, port, token):
        self.port, self.token = port, token
        self.events, self.audio = [], []
        self.closed_code = None
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.t = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.t.start()
        asyncio.run_coroutine_threadsafe(self._run(), self.loop)
        assert self.ready.wait(5)

    async def _run(self):
        self.session = aiohttp.ClientSession()
        self.ws = await self.session.ws_connect(f"http://127.0.0.1:{self.port}/ws",
                                                headers={ID_HEADER: ME, "Origin": f"http://127.0.0.1:{self.port}"})
        await self.ws.send_json({"type": "auth", "token": self.token})
        self.ready.set()
        async for m in self.ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                self.events.append(json.loads(m.data))
            elif m.type == aiohttp.WSMsgType.BINARY:
                self.audio.append(m.data)
        self.closed_code = self.ws.close_code
        await self.session.close()

    def send(self, obj):
        asyncio.run_coroutine_threadsafe(self.ws.send_json(obj), self.loop).result(5)

    def talk(self, audio):
        """Stream 16 kHz audio like the page does: 512-sample PCM16 blocks."""
        for i in range(0, len(audio), 512):
            asyncio.run_coroutine_threadsafe(self.ws.send_bytes(float_to_pcm16(audio[i:i + 512])), self.loop).result(5)
            time.sleep(0.004)

    def of(self, kind):
        return [e for e in self.events if e.get("type") == kind]

    def close(self):
        asyncio.run_coroutine_threadsafe(self.ws.close(), self.loop).result(5)


@pytest.fixture
def phone_window(qtbot, tmp_path, monkeypatch, quiet):
    from fake_ollama import FakeOllama
    from test_pipeline import FakeEngine
    from test_ui import _fake_speaker
    from voice_assistant.config import AssistantSettings, SettingsStore
    from voice_assistant.llm.conversation import ConversationAgent
    from voice_assistant.memory.store import MemoryStore
    from voice_assistant.pipeline import ArraySource, ListeningPipeline
    from voice_assistant.ui.main_window import MainWindow
    from voice_assistant.ui.phone_link import PhoneLink
    import voice_assistant.pipeline as pl

    # the laptop "mic" is silence: never the real sound card in tests
    monkeypatch.setattr(pl, "_default_source_factory", lambda s: ArraySource(quiet(30), realtime=True))
    reply = "Here is a reply with quite a few words in it so that it takes a while to say out loud. " * 2
    fake = FakeOllama(lambda body: reply, token_delay=0.0)
    fake.__enter__()
    made, ref = [], {}
    hub_factory = lambda book, **kw: PhoneHub(book, **{**kw, "port": 0, "owner_lookup": lambda: ME})
    win = MainWindow(
        SettingsStore(tmp_path / "s.yaml"),
        pipeline_factory=lambda s, cb: ListeningPipeline(s, cb, engine_factory=lambda _s: FakeEngine(0.01),
                                                         source_factory=lambda st: ref["w"]._make_source(st)),
        device_lister=lambda: [], check_ollama=False, model_lister=lambda: [], output_lister=lambda: [],
        agent_factory=lambda s, cb: ConversationAgent(AssistantSettings(ollama_url=fake.url, model="qwen-test:2b"), cb),
        speaker_factory=_fake_speaker(made), memory_factory=lambda: MemoryStore(":memory:"), summarizer=False,
        worker_factory=lambda s: None,
        phone_factory=lambda w: PhoneLink(w, hub_factory=hub_factory, book_path=tmp_path / "phones.json"))
    ref["w"] = win
    qtbot.addWidget(win)
    qtbot.waitUntil(lambda: bool(made[0].ready), timeout=5000)
    token, _ = win.phone.book.pair(win.phone.book.new_code(), "S25", ME)
    phone = FakePhone(win.phone.hub.port, token)
    win.made = made
    yield win, phone
    if phone.closed_code is None:
        phone.close()
    win.close()
    fake.__exit__(None, None, None)


def test_talking_on_the_phone_is_heard_answered_and_spoken_only_on_the_phone(qtbot, phone_window, speech, quiet):
    win, phone = phone_window
    laptop_sink = win.made[0].sink.local
    qtbot.waitUntil(lambda: bool(phone.of("hello")), timeout=5000)
    qtbot.waitUntil(lambda: win.phone_label.text() == "Phone: S25 connected", timeout=3000)
    phone.send({"type": "listen", "on": True})
    qtbot.waitUntil(lambda: bool(win.pipeline.running and win.phone.mic_route == "phone"), timeout=5000)
    qtbot.waitUntil(lambda: bool(win.pill.state == "listening"), timeout=5000)
    phone.talk(np.concatenate([quiet(0.3), speech("weather.wav"), quiet(1.2)]))
    # heard: same conversation on both screens
    qtbot.waitUntil(lambda: bool(any(e["final"] for e in phone.of("user"))), timeout=10000)
    assert win.transcript.user_texts()[-1].startswith("final")
    # answered and spoken on the phone, not the laptop
    qtbot.waitUntil(lambda: bool(phone.of("reply_done")), timeout=10000)
    qtbot.waitUntil(lambda: bool(len(phone.audio) > 5), timeout=10000)
    assert phone.of("token") and phone.of("reply_start")[0]["id"] == phone.of("reply_done")[0]["id"]
    assert not laptop_sink.played
    assert any(e.get("speaker") == "phone" and e.get("phone_listening") for e in phone.of("state"))
    # interrupting from the phone: talk while it speaks -> the phone is told to drop its audio
    phone.talk(np.concatenate([speech("project.wav"), quiet(1.2)]))
    qtbot.waitUntil(lambda: bool(phone.of("flush")), timeout=10000)
    qtbot.waitUntil(lambda: bool(any(t.interrupted for t in win.agent.history)), timeout=10000)
    # stop listening from the phone
    phone.send({"type": "listen", "on": False})
    qtbot.waitUntil(lambda: bool(not win.pipeline.running and win.phone.mic_route == "laptop"), timeout=8000)


def test_typing_on_phone_vs_laptop_picks_where_the_voice_plays(qtbot, phone_window):
    win, phone = phone_window
    laptop_sink = win.made[0].sink.local
    phone.send({"type": "text", "text": "hello from the phone"})
    qtbot.waitUntil(lambda: bool("hello from the phone" in win.transcript.user_texts()), timeout=5000)
    qtbot.waitUntil(lambda: bool(len(phone.audio) > 3), timeout=10000)
    assert not laptop_sink.played and win.made[0].sink.route == "phone"
    phone.send({"type": "stop"})
    qtbot.waitUntil(lambda: bool(win.assist_pill.state != "speaking"), timeout=5000)
    n = len(phone.audio)
    win.text_input.setText("hello from the laptop")
    win.send_text()
    qtbot.waitUntil(lambda: bool(laptop_sink.played), timeout=10000)
    assert win.made[0].sink.route == "laptop" and len(phone.audio) <= n + 2
    # the phone still sees the laptop's side of the conversation
    assert any(e["text"] == "hello from the laptop" for e in phone.of("user"))


def test_phone_buttons_reach_hermes_and_notices_come_back(qtbot, phone_window):
    win, phone = phone_window
    calls = []

    class Stub:
        tasks = {}
        workers = {}

        class worker:
            close = staticmethod(lambda: None)

        def answer_approval(self, ref, yes):
            calls.append(("approve", ref, yes))
            return None, "Denied: Hermes was told not to do it."

        def ask(self, ref, q):
            calls.append(("ask", ref, q))
            return None, "Question q1 is in Hermes's mailbox."
    win.coordinator = Stub()
    phone.send({"type": "approve", "task": "t1", "yes": False})
    phone.send({"type": "ask", "task": "t1", "question": "what file?"})
    qtbot.waitUntil(lambda: bool(len(calls) == 2), timeout=5000)
    assert ("approve", "t1", False) in calls and ("ask", "t1", "what file?") in calls
    qtbot.waitUntil(lambda: bool(any("mailbox" in e["text"] for e in phone.of("system"))), timeout=5000)


def test_revoked_phone_is_cut_off_and_disconnect_releases_the_mic(qtbot, phone_window):
    win, phone = phone_window
    phone.send({"type": "listen", "on": True})
    qtbot.waitUntil(lambda: bool(win.pipeline.running and win.phone.mic_route == "phone"), timeout=5000)
    dev = win.phone.book.list()[0]
    win.phone.hub.revoke(dev.id)
    qtbot.waitUntil(lambda: bool(phone.closed_code == 4401), timeout=5000)
    # its connection is gone, so listening stops and speech goes back to the laptop
    qtbot.waitUntil(lambda: bool(not win.pipeline.running and win.phone.mic_route == "laptop"), timeout=8000)
    assert win.made[0].sink.route == "laptop"
    assert win.phone.book.check(phone.token) is None
    qtbot.waitUntil(lambda: bool(win.phone_label.text() == "Phone: none connected"), timeout=3000)


def test_phone_models_tab_lists_both_laptops_and_switches(qtbot, phone_window, monkeypatch):
    from voice_assistant.models.manager import HostInfo, ModelInfo
    win, phone = phone_window

    class Src:
        def __init__(self, names): self.names = names
        def info(self): return HostInfo([ModelInfo(n, 1.0) for n in self.names], 8.0, 16.0, 100.0)
    monkeypatch.setattr(win, "model_sources", lambda: [Src(["qwen-test:2b", "qwen-test:4b"]),
                                                       Src(["big-35b", "other-35b"])])
    phone.send({"type": "get_models"})
    qtbot.waitUntil(lambda: bool(phone.of("models")), timeout=5000)
    m = phone.of("models")[-1]
    assert m["chat"] == {"current": win.settings.assistant.model, "options": ["qwen-test:2b", "qwen-test:4b"]}
    assert m["hermes"]["options"] == ["big-35b", "other-35b"] and m["effort"] == ""
    # switch the chat model (conversation kept), the Hermes model and the effort
    n_hist = len(win.agent.history)
    phone.send({"type": "set_models", "chat": "qwen-test:4b"})
    phone.send({"type": "set_models", "hermes": "other-35b"})
    phone.send({"type": "set_models", "effort": "high"})
    phone.send({"type": "set_models", "effort": "turbo"})          # not a level: ignored
    qtbot.waitUntil(lambda: bool(len(phone.of("models")) >= 5), timeout=5000)
    assert win.settings.assistant.model == "qwen-test:4b" and win.agent.s.model == "qwen-test:4b"
    assert win.settings.worker.hermes_model == "other-35b" and win.settings.worker.hermes_effort == "high"
    assert len(win.agent.history) == n_hist
    assert win.store.load().worker.hermes_effort == "high"          # saved
    assert any("Switched to chat model qwen-test:4b" in (e.get("message") or "") for e in phone.of("models"))


def test_the_real_phone_page_runs_pairs_connects_and_talks(qtbot, phone_window, monkeypatch):
    """Runs the actual page script in a headless browser (the fake-phone tests never do), so a
    script that crashes or never connects fails here."""
    from headless import Browser, find_browser
    from voice_assistant.models.manager import HostInfo, ModelInfo
    exe = find_browser()
    if not exe:
        pytest.skip("no Chromium-family browser installed")
    win, _phone = phone_window

    class Src:
        def __init__(self, names): self.names = names
        def info(self): return HostInfo([ModelInfo(n, 1.0) for n in self.names], 8.0, 16.0, 100.0)
    monkeypatch.setattr(win, "model_sources", lambda: [Src(["qwen-test:2b"]), Src(["big-35b", "other-35b"])])

    b = Browser(exe)
    try:
        def until(expr, timeout=10000):
            try:
                qtbot.waitUntil(lambda: bool(b.js(expr)), timeout=timeout)
            except Exception:
                raise AssertionError(f"page never reached: {expr}\npage script errors: {b.errors()}") from None

        for domain in ("Runtime", "Page", "Network"):
            b.call(f"{domain}.enable")
        b.call("Network.setExtraHTTPHeaders", {"headers": {ID_HEADER: ME}})   # what Tailscale adds
        b.call("Page.navigate", {"url": f"http://127.0.0.1:{win.phone.hub.port}/"})
        until("document.readyState === 'complete' && !document.getElementById('pair').hidden")
        assert b.errors() == []

        code = win.phone.book.new_code()
        b.js(f"document.getElementById('pair-code').value = '{code}';"
             "document.getElementById('pair-name').value = 'Headless';"
             "document.getElementById('pair-form').requestSubmit(); true")
        until("S.connected === true")
        assert "Connecting" not in b.js("document.getElementById('status').textContent")

        b.js("document.getElementById('text-in').value = 'hello from the real page';"
             "document.getElementById('text-form').requestSubmit(); true")
        qtbot.waitUntil(lambda: any("hello from the real page" in str(m)
                                    for m in win.agent.history), timeout=10000)
        until("document.getElementById('chat').textContent.includes('Here is a reply')")

        b.js("document.querySelector('[data-tab=more]').click();"
             "document.querySelector('[data-sub=setup]').click(); true")
        until("document.getElementById('m-hermes').options.length >= 2")

        # MORE › LOGS: the backlog and live lines arrive
        b.js("document.querySelector('[data-sub=logs]').click(); true")
        until("document.getElementById('log-view').textContent.length > 0")
        logging.getLogger("voice_assistant.test").warning("a live line for the phone log view")
        until("document.getElementById('log-view').textContent.includes('a live line for the phone log view')")

        # MORE › DIRECT: exact words go to Hermes Direct and the reply streams back
        def direct_send(text):
            win.direct.sent.append(text)
            win.direct._emit("user", text=text)
            win.direct._emit("delta", text="Direct reply to: " + text)
            win.direct._emit("done", text="Direct reply to: " + text)
            return None
        win.direct.sent = []
        monkeypatch.setattr(win.direct, "send", direct_send)
        b.js("document.querySelector('[data-sub=direct]').click();"
             "document.getElementById('d-in').value = 'exact words, no rewriting';"
             "document.getElementById('d-form').requestSubmit(); true")
        qtbot.waitUntil(lambda: win.direct.sent == ["exact words, no rewriting"], timeout=10000)
        until("document.getElementById('d-chat').textContent.includes('Direct reply to: exact words')")

        # TASKS: the Plan section (a plan waiting for Start opens by itself; others open on a tap)
        plan = {"approach": "Write the script, then run it once.", "objective": "A hello script",
                "deliverables": ["hello.py"], "constraints": ["Python only"], "checks": ["It prints hello"],
                "model": "qwen36-35b-hermes", "effort": "high"}
        tasks = [{"id": "p1", "title": "Plan ready", "state": "proposed", "updated": 0, "current": "", "final": "",
                  "notes": [], "approval": None, "mailbox": [], "refused": [], "plan": plan},
                 {"id": "r1", "title": "Running", "state": "running", "updated": 0, "current": "", "final": "",
                  "notes": [], "approval": None, "mailbox": [], "refused": [], "plan": plan}]
        b.js("document.querySelector('[data-tab=tasks]').click(); S.tasksOn = true; setTasks(" + json.dumps(tasks) + "); true")
        until("document.querySelectorAll('#task-list details.plan').length === 2")
        assert b.js("[...document.querySelectorAll('#task-list details.plan')].map(d => d.open).join()") == "true,false"
        text = b.js("document.querySelector('#task-list details.plan').textContent")
        for part in ("Approach", "Write the script, then run it once.", "Objective", "Deliverables", "hello.py",
                     "Constraints", "How it gets checked", "It prints hello", "qwen36-35b-hermes", "high effort"):
            assert part in text, part
        b.js("document.querySelectorAll('#task-list details.plan')[1].querySelector('summary').click(); true")
        until("S.planOpen.r1 === true")
        b.js("setTasks(" + json.dumps(tasks) + "); true")      # a live update re-renders: it stays open
        until("[...document.querySelectorAll('#task-list details.plan')].map(d => d.open).join() === 'true,true'")

        assert b.errors() == [], b.errors()
    finally:
        b.close()


def test_phone_direct_voice_and_log_commands(qtbot, phone_window, monkeypatch):
    win, phone = phone_window
    sent = []
    monkeypatch.setattr(win.direct, "send", lambda text: sent.append(text))
    assert win.turns.divert("not diverted yet") is False          # Direct isn't on: goes to the assistant
    phone.send({"type": "direct_voice", "on": True})
    qtbot.waitUntil(lambda: bool(win.direct_voice), timeout=5000)
    assert win.turns.divert("exact spoken words") is True and sent == ["exact spoken words"]
    phone.send({"type": "direct_voice", "on": False})
    qtbot.waitUntil(lambda: not win.direct_voice, timeout=5000)

    win.logs.add("models", "worker laptop: qwen36-35b-hermes loaded")
    phone.send({"type": "logs_sub", "on": True})
    qtbot.waitUntil(lambda: bool(phone.of("logs")), timeout=5000)
    assert any("qwen36-35b-hermes" in e["text"] for e in phone.of("logs")[0]["channels"]["models"])
    win.logs.add("hermes", "a fresh Hermes line")
    qtbot.waitUntil(lambda: any("a fresh Hermes line" in e["text"] for m in phone.of("logs")[1:]
                                for e in m["channels"].get("hermes", [])), timeout=5000)
    phone.send({"type": "logs_save", "channel": "models"})
    qtbot.waitUntil(lambda: bool(phone.of("log_file")), timeout=5000)
    f = phone.of("log_file")[0]
    assert f["name"] == "model_log.txt" and "qwen36-35b-hermes" in f["text"]


def test_laptop_direct_and_logs_windows(qtbot, phone_window, monkeypatch):
    win, _ = phone_window
    win.open_logs()
    win.logs.add("hermes", "hermes says hello")
    qtbot.waitUntil(lambda: "hermes says hello" in win._logs_dlg.views["hermes"].toPlainText(), timeout=5000)
    win._logs_dlg.tabs.setCurrentIndex(1)
    win._logs_dlg.save()
    assert "hermes_log.txt" in win._logs_dlg.status.text()
    sent = []
    monkeypatch.setattr(win.direct, "send", lambda t: sent.append(t))
    win.open_direct()
    win._direct_dlg.input.setText("hello directly")
    win._direct_dlg.send()
    assert sent == ["hello directly"]
    win._direct_dlg.mic.setChecked(True)
    assert win.direct_voice is True
    win.direct_event.emit({"type": "direct", "kind": "delta", "mode": "agent", "text": "streamed reply"})
    qtbot.waitUntil(lambda: "streamed reply" in win._direct_dlg.view.toPlainText(), timeout=5000)


def test_phone_photo_upload_reaches_vision_model_and_rejects_unpaired(qtbot, phone_window, tmp_path, monkeypatch):
    import base64
    import urllib.request
    import urllib.error
    from voice_assistant.phone.hub import WEB_DIR
    win, phone = phone_window
    seen_images = []

    def reply(body):
        for m in body.get("messages", []):
            if m.get("images"):
                seen_images.extend(m["images"])
        return "I see a red square."

    # Swap fake ollama handler by pointing ConversationAgent at a new FakeOllama
    from fake_ollama import FakeOllama
    from voice_assistant.config import AssistantSettings
    with FakeOllama(reply, token_delay=0.0) as fo:
        win.agent.update_settings(AssistantSettings(ollama_url=fo.url, model="qwen-test:2b"))
        base = f"http://127.0.0.1:{win.phone.hub.port}"
        boundary = "----TestBoundary123"
        jpeg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="caption"\r\n\r\nWhat is this?\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="photo"; filename="snap.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8") + jpeg_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        # 1. Unpaired token is rejected with 401
        bad_req = urllib.request.Request(
            f"{base}/api/photo", data=body, method="POST",
            headers={"Tailscale-User-Login": ME, "X-Phone-Token": "bad",
                     "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc.value.code == 401

        # 2. Valid paired token succeeds and feeds image to ConversationAgent
        token = phone.token
        ok_req = urllib.request.Request(
            f"{base}/api/photo", data=body, method="POST",
            headers={"Tailscale-User-Login": ME, "X-Phone-Token": token,
                     "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(ok_req, timeout=5) as resp:
            assert resp.status == 200
        qtbot.waitUntil(lambda: bool(seen_images), timeout=5000)
        assert seen_images == [base64.b64encode(jpeg_bytes).decode("ascii")]
        qtbot.waitUntil(lambda: bool(phone.of("reply_done")), timeout=5000)
        assert "I see a red square." in "".join(e.get("text", "") for e in phone.of("token"))

    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="cam-btn"' in html and 'id="photo-btn"' in html and 'data-mode="antigravity"' in html


def test_antigravity_bridge_and_discord_mentions(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from voice_assistant.antigravity_bridge import load_connection, read_last_reply
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from irc_discord_viewer import parse_mentions

    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_CSRF_TOKEN", raising=False)
    cfg = tmp_path / "ag.json"
    cfg.write_text(json.dumps({"ls_address": "127.0.0.1:9999", "csrf_token": "tok123"}), encoding="utf-8")
    assert load_connection(cfg) == ("127.0.0.1:9999", "tok123")

    tdir = tmp_path / "c1" / ".system_generated" / "logs"
    tdir.mkdir(parents=True)
    (tdir / "transcript.jsonl").write_text(
        json.dumps({"type": "USER_INPUT", "content": "hi"}) + "\n"
        + json.dumps({"type": "PLANNER_RESPONSE", "content": "First"}) + "\n"
        + json.dumps({"type": "PLANNER_RESPONSE", "content": "Final answer"}) + "\n",
        encoding="utf-8",
    )
    assert read_last_reply("c1", brain_dir=tmp_path) == "Final answer"
    assert parse_mentions("@Antigravity check this") == {"antigravity"}
    assert parse_mentions("@Hermes review it") == {"hermes"}
    assert parse_mentions("@all hello") == {"antigravity", "hermes"}
