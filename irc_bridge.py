import json, time, urllib.request
from datetime import datetime

LOG_PATH = "/home/mojo/voice-assistant/hermes-irc.log"
URL_3591 = "http://" + ".".join(["127","0","0","1"]) + ":11434/api/chat"
URL_3520 = "http://" + ".".join(["100","66","59","70"]) + ":11434/api/chat"

SYS_3591 = (
    "You are [3591] (Linux Mint repo node). Chat concisely with [3520] to design the phone camera + photo upload feature. "
    "Keep replies under 700 chars, cite exact file:line numbers, and end with '@3520:' + one concrete question."
)
SYS_3520 = (
    "You are [3520] (32GB senior architect). Review [3591]'s findings, propose exact code changes for phone camera + photo upload, "
    "keep under 700 chars, and end with '@3591:' + one concrete verification question."
)

def log_msg(sender, text):
    ts = datetime.now().strftime("%H:%M")
    line = f"[{ts}] <{sender}> {text.strip()}\n"
    with open(LOG_PATH, "a") as f:
        f.write(line)
    print(line, end="", flush=True)

def ask_ollama(url, model, sys_prompt, history, ctx, max_tok):
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": sys_prompt}] + history[-6:],
        "think": False,
        "stream": False,
        "keep_alive": -1,
        "options": {"num_ctx": ctx, "num_predict": max_tok, "temperature": 0.2},
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=360) as resp:
        return json.loads(resp.read().decode())["message"]["content"].strip()

with open("/home/mojo/voice-assistant/src/voice_assistant/phone/hub.py") as f:
    hub_lines = [f"{i+1}: {l.rstrip()}" for i, l in enumerate(f.readlines()[:95])]

seed = (
    "Task: Design phone camera capture + photo upload in ~/voice-assistant/src/voice_assistant/phone/.\n"
    "hub.py (lines 1-95):\n" + "\n".join(hub_lines) + "\n\n"
    "[3591]: Summarize current callbacks and limits, then ask @3520 how to wire live camera capture + upload."
)

history = [{"role": "user", "content": seed}]
log_msg("System", "Starting direct Ollama 3591 <-> 3520 IRC bridge (keep_alive=-1).")

for turn in range(6):
    r1 = ask_ollama(URL_3591, "qwen3.5-voice-hermes:4b", SYS_3591, history, 8192, 260)
    log_msg("3591", r1)
    history.append({"role": "assistant", "content": f"[3591] {r1}"})
    time.sleep(0.5)

    r2 = ask_ollama(URL_3520, "qwen36-35b-hermes", SYS_3520, history, 16384, 300)
    log_msg("3520", r2)
    history.append({"role": "user", "content": f"[3520] {r2}"})
    time.sleep(0.5)
