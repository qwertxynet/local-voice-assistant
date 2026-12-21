# Troubleshooting

**"Could not open microphone"**: pick another device under Mic. On Windows,
the "MME" entries are the most compatible; "WASAPI" has lower latency but
needs the device's native sample rate (handled automatically). Check
Windows Settings → Privacy → Microphone allows desktop apps.

**Nothing is transcribed / the meter never turns green**: speech
sensitivity is too strict, or the wrong mic is selected. Lower *Speech
sensitivity* to 0.35–0.4 in Settings. If the meter bars don't move at all,
the mic is muted or it's the wrong device.

**My sentence gets cut into two bubbles**: you paused longer than *Silence
that ends your turn* (700 ms default). Raise it to 900–1200 ms.

**Responses feel slow to finalize**: use a smaller model (`tiny.en`), or
lower *Silence that ends your turn*. On the 3520, `base.en` on CPU takes
about 1.5 s per utterance; `tiny.en` about 0.8 s.

**First start hangs on "Loading model"**: the model is downloading. Needs
internet once. Logs: `data/logs/app.log`.

**CUDA on the Quadro M620 (3520)**: only 2 GB VRAM, and in testing a GPU
run hung. Keep STT on CPU on that machine; that GPU is better left to Ollama.

**Linux: no audio devices**: `sudo apt install libportaudio2`. Qt
"xcb plugin" errors: `sudo apt install libxcb-cursor0`.

**Linux: CUDA errors (libcublas / libcudnn not found)**: run
`.venv/bin/pip install -r requirements-linux-cuda.txt` and start the app via
`scripts/run.sh`, which sets `LD_LIBRARY_PATH`.

**"Ollama offline" / no replies**: start Ollama (Windows: the Ollama app
in the tray; Linux: `systemctl start ollama`). Transcription keeps working
without it. If the message says the model isn't installed, run the
`ollama pull ...` command it shows.

**Replies are slow**: try the 2B model, or tick *Run on CPU only* in
Settings. On a small GPU (like the 2 GB Quadro M620) partial GPU offload can
be slower than pure CPU. The first reply after starting is slower while the
model loads.

**It interrupts itself / answers its own words** (speakers, no headphones):
the mic hears the assistant. Use headphones, keep Settings → Voice →
Interrupting on *Careful*, or on Linux enable PipeWire echo cancellation
(done on the 3591): put this in `~/.config/pipewire/pipewire.conf.d/60-echo-cancel.conf`
and run `systemctl --user restart pipewire pipewire-pulse wireplumber`:

```
context.modules = [
  { name = libpipewire-module-echo-cancel
    args = {
      library.name = aec/libspa-aec-webrtc
      monitor.mode = false
      source.props = { node.name = "echo-cancel-source" node.description = "Mic (echo cancelled)" }
      sink.props = { node.name = "echo-cancel-sink" node.description = "Speakers (echo cancelled)" }
    }
  }
]
```

"Mic (echo cancelled)" and "Speakers (echo cancelled)" become the defaults; then
*Fast* interrupting works (stops ~0.3 s after you start talking). Delete the
file and restart PipeWire to undo.

**No voice / "Voice output unavailable"**: the Kokoro model downloads on first
start (needs internet once); check `data/logs/app.log`. Text replies still work.

**Tests**: `scripts\test.ps1`. Real-model tests: `scripts\test.ps1 -Slow`.
