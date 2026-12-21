"""Unattended end-to-end check on a real machine: real mic, real Whisper, real Ollama.

Plays the fixture clips out of the speakers while the app listens through the
microphone (acoustic loopback), then saves a screenshot and prints the measured
latencies from metrics.jsonl. Linux: needs `paplay` (PipeWire/PulseAudio).

    VA_DATA_DIR=/tmp/va-live scripts/run.sh   # not this; run directly:
    PYTHONPATH=src .venv/bin/python tools/live_check.py [out.png]
"""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from voice_assistant.config import SettingsStore, data_dir
from voice_assistant.ui.main_window import MainWindow
from voice_assistant.ui.theme import STYLESHEET
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "screenshots" / "live-check.png"
FIX = ROOT / "tests" / "fixtures"
# (seconds after listening starts, clip). Gaps leave time for the reply.
SCRIPT = [(6, "weather.wav"), (24, "project.wav"), (42, "hello.wav")]
END = 60
# With echo cancellation on, clips must bypass the AEC's reference path (play straight to the
# hardware sink), or they'd be cancelled like the assistant's own voice.
PLAY = ["paplay"] + (["-d", os.environ["LIVE_SINK"]] if os.environ.get("LIVE_SINK") else [])
if os.environ.get("LIVE_SCRIPT") == "barge":
    # interrupt the first reply 1.5 s after it starts talking (approximate)
    SCRIPT = [(6, "weather.wav"), (11, "project.wav")]
    END = 30

app = QApplication(sys.argv)
app.setStyleSheet(STYLESHEET)
store = SettingsStore()
win = MainWindow(store)
win.resize(900, 760)
win.show()
s = store.load()
if os.environ.get("LIVE_BARGE"):
    s.voice.barge_in = os.environ["LIVE_BARGE"]
    store.save(s)
    win.settings = s
    win.turns.update_settings(s.voice)
print("settings: stt", s.stt.model, s.stt.device, s.stt.compute_type, "| llm", s.assistant.model, "num_gpu", s.assistant.num_gpu)
states = []
win.bridge.state.connect(states.append)
QTimer.singleShot(4000, win.toggle_listening)  # let Ollama preload first
for at, clip in SCRIPT:
    QTimer.singleShot(int((4 + at) * 1000), lambda c=clip: subprocess.Popen(PLAY + [str(FIX / c)]))


def finish():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    win.grab().save(str(OUT))
    print("engine:", win.engine_label.text(), "|", win.voice_label.text())
    print("metrics:", win.metric_label.text(), "|", win.llm_metric_label.text(), "|", win.voice_metric_label.text())
    from voice_assistant.ui.widgets import Bubble
    print("system:", [b.body.text() for b in win.transcript.findChildren(Bubble) if b.who == "system"])
    print("states:", states)
    print("heard:", win.transcript.user_texts())
    print("replies:", win.transcript.assistant_texts())
    m = data_dir() / "metrics.jsonl"
    if m.exists():
        for line in m.read_text().splitlines():
            d = json.loads(line)
            if d.get("type") in ("stt_final", "llm_reply", "voice_reply", "interrupt"):
                keep = {k: d[k] for k in d if k in ("type", "text", "stt_ms", "latency_ms", "ms", "from",
                        "first_token_ms", "speech_to_first_token_ms", "tokens_per_s", "reason", "heard_words", "after_speech_start_ms")}
                print(json.dumps(keep))
    print("history:")
    for t in win.agent.history:
        print(f"  {t.role}: {t.content}")
    print("saved", OUT)
    win.close()
    app.quit()


QTimer.singleShot((4 + END) * 1000, finish)
app.exec()
