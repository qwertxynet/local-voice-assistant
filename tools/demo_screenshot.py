"""Launch the real window, feed fixture speech through real Whisper, save a screenshot.
Also starts the real microphone briefly to confirm the live path reaches 'listening'."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from conftest import load_wav, silence
from voice_assistant.config import SettingsStore
from voice_assistant.pipeline import ArraySource, ListeningPipeline
from voice_assistant.ui.main_window import MainWindow
from voice_assistant.ui.theme import STYLESHEET
import tempfile

mode = sys.argv[1] if len(sys.argv) > 1 else "sim"
app = QApplication(sys.argv)
app.setStyleSheet(STYLESHEET)
store = SettingsStore(Path(tempfile.mkdtemp()) / "s.yaml")
if mode == "sim":
    audio = np.concatenate([silence(0.5), load_wav("weather.wav"), silence(1.2), load_wav("project.wav"), silence(0.8), load_wav("hello.wav")[:16000 * 2]])
    src = ArraySource(audio, realtime=True)
    factory = lambda s, cb: ListeningPipeline(s, cb, source_factory=lambda _s: src)
    win = MainWindow(store, pipeline_factory=factory)
else:
    win = MainWindow(store)
win.show()
win.toggle_listening()
states = []
win.bridge.state.connect(states.append)
def snap():
    out = ROOT / "docs" / "screenshots" / f"phase1-{mode}.png"
    win.grab().save(str(out))
    print("states:", states, "| transcript:", win.transcript.user_texts(), "| saved", out)
    win.pipeline.stop(3)
    app.quit()
QTimer.singleShot(int(float(sys.argv[2]) * 1000) if len(sys.argv) > 2 else 11000, snap)
app.exec()
