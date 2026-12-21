"""UI smoke tests (pytest-qt) with a fake STT engine, simulated mic and fake Ollama."""
import numpy as np
import pytest

from fake_ollama import FakeOllama
from test_pipeline import FakeEngine
from voice_assistant.config import AssistantSettings, SettingsStore
from voice_assistant.llm.conversation import ConversationAgent
from voice_assistant.pipeline import ArraySource, ListeningPipeline
from voice_assistant.ui.main_window import MainWindow
from voice_assistant.ui.settings_dialog import SettingsDialog
from voice_assistant.ui.theme import STYLESHEET


@pytest.fixture
def fake_ollama():
    with FakeOllama(lambda body: f"You said: {body['messages'][-1]['content']}") as f:
        yield f


def _fake_speaker(store):
    from test_voice import FakeTts
    from voice_assistant.audio.output import VirtualSink
    from voice_assistant.speech.speaker import Speaker

    def make(settings, cb):
        sp = Speaker(settings.voice, VirtualSink(24000, speed=1.0), lambda vs, p: FakeTts(), cb)
        store.append(sp)
        return sp
    return make


def _window(qtbot, tmp_path, audio, fake, speaker_factory=lambda s, cb: None, memory=None, agent_factory=None,
            worker_factory=lambda s: None):
    src = ArraySource(audio, realtime=False)
    factory = lambda s, cb: ListeningPipeline(s, cb, engine_factory=lambda _s: FakeEngine(0.01),
                                              source_factory=lambda _s: src)
    from voice_assistant.memory.store import MemoryStore

    memory = memory or MemoryStore(":memory:")
    agent_factory = agent_factory or (lambda s, cb: ConversationAgent(
        AssistantSettings(ollama_url=fake.url, model="qwen-test:2b"), cb))
    win = MainWindow(SettingsStore(tmp_path / "s.yaml"), pipeline_factory=factory,
                     device_lister=lambda: ["Test Mic (MME)"], agent_factory=agent_factory,
                     model_lister=lambda: ["qwen-test:2b"], check_ollama=False,
                     speaker_factory=speaker_factory, output_lister=lambda: ["Test Speaker (ALSA)"],
                     memory_factory=lambda: memory, summarizer=False, worker_factory=worker_factory)
    win.setStyleSheet(STYLESHEET)
    qtbot.addWidget(win)
    return win, src


def test_voice_turns_get_replies(qtbot, tmp_path, speech, quiet, fake_ollama):
    audio = np.concatenate([quiet(0.3), speech("weather.wav"), quiet(1.2), speech("project.wav"), quiet(1.2)])
    win, src = _window(qtbot, tmp_path, audio, fake_ollama)
    win.show()
    assert win.pill.state == "idle"
    win.toggle_listening()
    qtbot.waitUntil(lambda: len(win.transcript.user_texts()) == 2, timeout=15000)
    assert win.transcript.user_texts()[0].startswith("final")
    assert "median" in win.metric_label.text()
    # Wait for the streamed text, not just the bubble: on a fast machine the bubble exists
    # while it still says "You said:".
    qtbot.waitUntil(lambda: any(t.startswith("You said: final") for t in win.transcript.assistant_texts()),
                    timeout=10000)
    win.toggle_listening()
    qtbot.waitUntil(lambda: win.pill.state == "idle", timeout=10000)
    assert win.mic_btn.isEnabled()
    win.close()


def test_typed_message_gets_streamed_reply(qtbot, tmp_path, quiet, fake_ollama):
    win, _ = _window(qtbot, tmp_path, quiet(0.1), fake_ollama)
    win.text_input.setText("hello assistant")
    win.send_text()
    assert win.text_input.text() == ""
    qtbot.waitUntil(lambda: win.transcript.assistant_texts() == ["You said: hello assistant"], timeout=5000)
    assert "first word" in win.llm_metric_label.text()
    qtbot.waitUntil(lambda: win.assist_pill.state == "ready", timeout=3000)
    win.close()


def test_device_choice_persists(qtbot, tmp_path, quiet, fake_ollama):
    win, _ = _window(qtbot, tmp_path, quiet(0.1), fake_ollama)
    win.device_combo.setCurrentIndex(1)
    win._device_chosen(1)
    assert SettingsStore(tmp_path / "s.yaml").load().audio.input_device == "Test Mic (MME)"
    win.close()


def test_settings_dialog_assistant_fields(qtbot, tmp_path):
    from voice_assistant.config import Settings

    dlg = SettingsDialog(Settings(), ["Mic A"], model_lister=lambda: ["m1:2b", "m2:4b"])
    qtbot.addWidget(dlg)
    dlg.llm_model.setCurrentText("m2:4b")
    dlg.cpu_only.setChecked(True)
    dlg.persona.setPlainText("Be brief.")
    s = dlg.result_settings()
    assert s.assistant.model == "m2:4b" and s.assistant.num_gpu == 0 and s.assistant.persona == "Be brief."


def test_reply_is_spoken_and_stop_button_silences_it(qtbot, tmp_path, quiet):
    long = "One two three four five six seven eight nine ten. " * 3
    with FakeOllama(long, token_delay=0.0) as fake:
        made = []
        win, _ = _window(qtbot, tmp_path, quiet(0.1), fake, _fake_speaker(made))
        assert win.voice_btn.isChecked() and win.voice_btn.isEnabled()
        qtbot.waitUntil(lambda: made[0].ready, timeout=3000)
        win.text_input.setText("count for me")
        win.send_text()
        qtbot.waitUntil(lambda: win.assist_pill.state == "speaking", timeout=5000)
        qtbot.waitUntil(lambda: "send→first sound" in win.voice_metric_label.text(), timeout=5000)
        assert win.stop_btn.isEnabled()
        qtbot.wait(600)
        win.stop_btn.click()
        qtbot.waitUntil(lambda: win.assist_pill.state != "speaking", timeout=3000)
        # history keeps only what was heard
        qtbot.waitUntil(lambda: any(t.interrupted for t in win.agent.history), timeout=3000)
        heard = [t for t in win.agent.history if t.role == "assistant"][-1].content
        assert heard.endswith("[cut off]") and len(heard.split()) < 12
        win.close()


def test_voice_toggle_persists(qtbot, tmp_path, quiet, fake_ollama):
    made = []
    win, _ = _window(qtbot, tmp_path, quiet(0.1), fake_ollama, _fake_speaker(made))
    win.voice_btn.click()
    assert not win.voice_btn.isChecked() and "🔇" in win.voice_btn.text()
    assert SettingsStore(tmp_path / "s.yaml").load().voice.enabled is False
    win.close()


def test_settings_dialog_voice_fields(qtbot):
    from voice_assistant.config import Settings

    dlg = SettingsDialog(Settings(), ["Mic A"], model_lister=lambda: [], output_devices=["Spk (ALSA)"])
    qtbot.addWidget(dlg)
    dlg.voice_name.setCurrentText("bm_george")
    dlg.voice_speed.setValue(1.2)
    dlg.barge.setCurrentIndex(dlg.barge.findData("fast"))
    dlg.output.setCurrentIndex(1)
    v = dlg.result_settings().voice
    assert (v.voice, v.speed, v.barge_in, v.output_device) == ("bm_george", 1.2, "fast", "Spk (ALSA)")


def test_restart_restores_transcript_and_recall_links(qtbot, tmp_path, quiet):
    from voice_assistant.config import MemorySettings
    from voice_assistant.memory.store import MemoryStore

    store = MemoryStore(tmp_path / "memory.db")
    store.start_session()
    first = store.add_turn("user", "My locker code is 4417.")
    store.add_turn("assistant", "Locker 4417, got it.")
    for i in range(12):
        store.add_turn("user", f"filler message {i} about the weather today")
    with FakeOllama(lambda b: "It's 4417.", token_delay=0.0) as fake:
        af = lambda s, cb: ConversationAgent(AssistantSettings(ollama_url=fake.url, model="qwen-test:2b"), cb,
                                             memory=store, memory_settings=MemorySettings(verbatim_chars=300))
        win, _ = _window(qtbot, tmp_path, quiet(0.1), fake, memory=store, agent_factory=af)
        from voice_assistant.ui.widgets import Bubble
        system = [b.body.text() for b in win.transcript.findChildren(Bubble) if b.who == "system"]
        assert any(t.startswith("Restored from memory") for t in system)
        assert "Memory: 14 turns" in win.memory_label.text()
        win.text_input.setText("what's my locker code?")
        win.send_text()
        qtbot.waitUntil(lambda: "It's 4417." in win.transcript.assistant_texts(), timeout=5000)
        foot = [b.foot.text() for b in win.transcript.findChildren(Bubble) if not b.foot.isHidden()]
        assert foot and f"turn:{first}" in foot[0]
        assert store.turn_count() == 16                       # question + reply saved
        win.close()


def test_memory_dialog_search_edit_delete(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from voice_assistant.memory.store import MemoryStore
    from voice_assistant.ui.memory_dialog import MemoryDialog

    store = MemoryStore(tmp_path / "memory.db")
    store.start_session()
    t = store.add_turn("user", "My dentist is Dr. Patel on Friday.")
    store.add_fact("fact", "The user's dentist is Dr. Patel.", t)
    dlg = MemoryDialog(store)
    qtbot.addWidget(dlg)
    dlg.query.setText("dentist")
    dlg.search()
    assert dlg.results.count() == 1
    dlg.show_turn(t)
    assert "Dr. Patel" in dlg.context.toPlainText()
    assert dlg.facts.count() == 1 and "1 facts" in dlg.stats.text()
    dlg.facts.setCurrentRow(0)
    dlg.delete_fact()
    assert store.facts() == []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Yes)
    dlg.forget_all()
    assert store.turn_count() == 0


def test_hermes_task_from_chat_to_announcement(qtbot, tmp_path, quiet, monkeypatch):
    from fake_hermes import FakeHermes
    from voice_assistant.tasks import brief as brief_mod
    from voice_assistant.tasks.coordinator import Brief
    monkeypatch.setattr(brief_mod.BriefWriter, "__call__",
                        lambda self, req, ctx="": Brief(title="Photo rename script", objective=req))
    from voice_assistant.tasks.desk import ToolDesk
    from voice_assistant.tasks.tools import TOOL_RULES, TOOLS
    from voice_assistant.tasks.worker import HermesWorker
    from voice_assistant.ui.widgets import Bubble

    key = "k" * 32

    def reply(body):
        last = body["messages"][-1]
        if last["role"] == "tool":
            return "Handed it to Hermes."
        if last["content"].startswith("[Background update"):
            return "Hermes finished the rename script."
        return {"tool_calls": [{"function": {"name": "delegate_task",
                                             "arguments": {"request": "photo rename script", "major": False}}}]}

    def script(run):
        yield {"event": "tool.started", "tool": "write_file", "preview": "rename.py"}
        yield {"event": "tool.completed", "tool": "write_file", "duration": 0.1, "error": False}
        yield {"event": "message.delta", "delta": "Wrote rename.py; tested on 3 files."}
        yield {"event": "run.completed", "completed": True}

    with FakeHermes(key=key, script=script, step_delay=0.3) as fh, FakeOllama(reply, token_delay=0.0) as fo:
        holder = {}

        def af(s, cb):
            holder["agent"] = ConversationAgent(AssistantSettings(ollama_url=fo.url, model="qwen-test:2b"), cb,
                                                tools=TOOLS, tool_handler=lambda n, a, u: holder["desk"](n, a, u),
                                                tool_rules=TOOL_RULES)
            return holder["agent"]
        win, _ = _window(qtbot, tmp_path, quiet(0.1), fo, agent_factory=af,
                         worker_factory=lambda s: HermesWorker(fh.url, key))
        holder["desk"] = ToolDesk(win.coordinator, win._recent_context)
        win.text_input.setText("write me a script that renames my photos by date")
        win.send_text()
        # the start confirmation is said word for word (SAY EXACTLY), not in the model's words
        said = "Started Photo rename script on the 3520 with the big Hermes. You can follow it in Tasks."
        qtbot.waitUntil(lambda: said in win.transcript.assistant_texts(), timeout=5000)
        qtbot.waitUntil(lambda: "Hermes finished the rename script." in win.transcript.assistant_texts(), timeout=8000)
        system = [b.body.text() for b in win.transcript.findChildren(Bubble) if b.who == "system"]
        assert any("handed to Hermes" in t for t in system) and any("finished" in t for t in system)
        assert win.coordinator.tasks and list(win.coordinator.tasks.values())[0].state == "completed"
        win.close()


def test_local_worker_available_without_big_worker(qtbot, tmp_path, quiet, fake_ollama, monkeypatch):
    from test_tasks import FakeWorker
    worker = FakeWorker()
    worker.health = lambda: (True, 'local connected')
    worker.close = lambda: None
    monkeypatch.setattr(MainWindow, '_make_local_worker', lambda self, factory: worker)
    win, _ = _window(qtbot, tmp_path, quiet(.1), fake_ollama, worker_factory=lambda s: None)
    assert win.coordinator is not None
    assert win.coordinator.workers == {'3591': worker}
    assert win.tasks_btn.isEnabled()
    win.close()


def test_face_input_opens_with_camera_off(qtbot, tmp_path, quiet, fake_ollama):
    from PySide6.QtCore import QProcess
    win,_=_window(qtbot,tmp_path,quiet(.1),fake_ollama)
    win.face_btn.click()
    assert win._face_dialog.isVisible()
    assert win._face_dialog.process.state() == QProcess.NotRunning
    assert not win._face_dialog.arm.isChecked()
    win._face_dialog.close()
    win.face_btn.click()
    assert win._face_dialog.isVisible() and win._face_dialog._watchdog.isActive()
    win.close()


def test_announcement_dedupe_cooldown(qtbot, tmp_path, quiet, fake_ollama, monkeypatch):
    from voice_assistant.ui import main_window as mw_mod
    win, _ = _window(qtbot, tmp_path, quiet(.1), fake_ollama)
    now = [1000.0]
    monkeypatch.setattr(mw_mod.time, "time", lambda: now[0])
    msg = "Hermes wants permission on 'Task': run ls."
    win._queue_announcement(None, msg, "high")
    now[0] += 30.0
    win._queue_announcement(None, msg, "high")
    assert len(win._announce_queue) == 1
    now[0] += 35.0
    win._queue_announcement(None, msg, "high")
    assert len(win._announce_queue) == 2
    win.close()
