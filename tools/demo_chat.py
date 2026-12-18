"""Open the real window against real Ollama, send typed messages, save a screenshot."""
import sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from voice_assistant.config import SettingsStore
from voice_assistant.ui.main_window import MainWindow
from voice_assistant.ui.theme import STYLESHEET

msgs = sys.argv[1:] or ["Hey, quick one: is it smart to keep my laptop plugged in all the time?"]
app = QApplication(sys.argv)
app.setStyleSheet(STYLESHEET)
win = MainWindow(SettingsStore(Path(tempfile.mkdtemp()) / "s.yaml"))
win.show()
queue = list(msgs)
def next_msg():
    if queue:
        win.text_input.setText(queue.pop(0)); win.send_text()
def on_done(*_):
    if queue:
        QTimer.singleShot(300, next_msg)
    else:
        QTimer.singleShot(500, finish)
def finish():
    out = ROOT / "docs" / "screenshots" / "phase2-chat.png"
    win.grab().save(str(out))
    print("replies:", [t[:120] for t in win.transcript.assistant_texts()])
    print("metric:", win.llm_metric_label.text(), "| num_gpu:", win.settings.assistant.num_gpu, "| saved", out)
    app.quit()
win.abridge.reply_done.connect(on_done)
QTimer.singleShot(8000, next_msg)       # give the model time to preload
QTimer.singleShot(240000, finish)       # safety timeout
app.exec()
