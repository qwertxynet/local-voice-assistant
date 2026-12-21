"""Serve the phone page with made-up data, to look at it in a desktop browser.

Run:  python tools/phone_demo.py   then open http://127.0.0.1:8766 and type the code it prints.
No Tailscale check (local only), no voice: commands are just printed.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_assistant.phone.hub import PhoneHub  # noqa: E402
from voice_assistant.phone.pairing import PairingBook  # noqa: E402

now = time.time()
DEMO = {
    "conversation": [
        {"role": "user", "text": "Can you have Hermes write a temperature converter with tests?"},
        {"role": "assistant", "text": "Sure. I've drafted the plan and handed it to Hermes. I'll tell you when it's done."},
        {"role": "user", "text": "What's it doing right now?"},
        {"role": "assistant", "text": "It's running the acceptance test, because the deliverable says the unittest suite has to pass.", "cut": False},
    ],
    "tasks": [
        {"id": "t1", "title": "Temperature converter", "state": "running", "updated": now, "current": "terminal: python -m unittest discover tempconv -v",
         "final": "", "approval": None, "refused": [],
         "notes": [{"t": now - 220, "text": "Creating the tempconv folder - because unittest discover needs a package."},
                   {"t": now - 180, "text": "Writing tempconv.py and its tests - because the task asks for c_to_f and f_to_c."},
                   {"t": now - 30, "text": "Running the acceptance test - because the deliverable requires it to pass."}],
         "mailbox": [{"id": 1, "q": "Which file are you working on?", "a": "tempconv/test_tempconv.py, then I'll run the tests."}]},
        {"id": "t2", "title": "Clean up old build folder", "state": "waiting_approval", "updated": now, "current": "terminal: rm -rf build",
         "final": "", "approval": "terminal: rm -rf C:\\Users\\you\\hermes-work\\build", "refused": [], "notes": [], "mailbox": []},
        {"id": "t3", "title": "Word counter", "state": "completed", "updated": now - 4000, "current": "", "approval": None, "refused": [],
         "final": "All done: wordcount.py counts words in a file; 9 tests pass.", "notes": [], "mailbox": []},
    ],
    "state": {"listen": "idle", "assist": "ready", "speaker": "phone", "phone_listening": False},
    "tasks_on": True,
}

book = PairingBook(Path(tempfile.mkdtemp()) / "phones.json")
hub = PhoneHub(book, port=8766, require_tailscale=False, snapshot=lambda: DEMO,
               on_command=lambda cid, m: print("phone ->", m, flush=True))
assert hub.start(), hub.error
print("Open http://127.0.0.1:8766  pairing code:", book.new_code(), flush=True)
try:
    while True:
        time.sleep(60)
        print("new code:", book.new_code(), flush=True)
except KeyboardInterrupt:
    hub.close()
