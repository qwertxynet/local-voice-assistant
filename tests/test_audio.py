import numpy as np

from voice_assistant.audio.endpointing import Endpointer
from voice_assistant.audio.resample import StreamResampler
from voice_assistant.audio.vad import FRAME, StreamingVad
from voice_assistant.config import VadSettings


# ---- resampler --------------------------------------------------------------
def test_resampler_rate_and_continuity():
    sr = 48000
    t = np.arange(sr * 2) / sr
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    r = StreamResampler(sr, 16000)
    out = np.concatenate([r.process(tone[i:i + 1536]) for i in range(0, tone.size, 1536)])
    assert abs(out.size - 32000) <= 2
    # a clean 440 Hz tone: dominant FFT bin at 440 Hz, no discontinuity spikes
    spec = np.abs(np.fft.rfft(out[1000:17000]))
    peak_hz = np.argmax(spec) * 16000 / 16000
    assert abs(peak_hz - 440) <= 2
    assert np.max(np.abs(np.diff(out[100:]))) < 0.25


def test_resampler_attenuates_aliasing():
    sr = 48000
    t = np.arange(sr) / sr
    high = np.sin(2 * np.pi * 12000 * t).astype(np.float32)  # above 8 kHz Nyquist
    out = StreamResampler(sr, 16000).process(high)
    assert np.sqrt(np.mean(out[200:] ** 2)) < 0.05


def test_resampler_passthrough():
    x = np.ones(512, dtype=np.float32)
    assert StreamResampler(16000).process(x) is not None
    assert StreamResampler(16000).process(x).size == 512


# ---- VAD --------------------------------------------------------------------
def test_vad_separates_speech_from_silence(speech, quiet):
    vad = StreamingVad()
    sil = [p for _, p in vad.process(quiet(1.0))]
    vad.reset()
    sp = [p for _, p in vad.process(speech("hello.wav"))]
    assert max(sil) < 0.3
    assert np.mean(np.array(sp) > 0.5) > 0.4


def test_vad_handles_arbitrary_block_sizes(speech):
    audio = speech("hello.wav")
    a, b = StreamingVad(), StreamingVad()
    whole = [p for _, p in a.process(audio)]
    pieces = []
    for i in range(0, audio.size, 333):
        pieces += [p for _, p in b.process(audio[i:i + 333])]
    assert len(whole) == len(pieces) == audio.size // FRAME
    assert np.allclose(whole, pieces, atol=1e-5)


# ---- endpointing -------------------------------------------------------------
def _run(ep, probs):
    events = []
    for p in probs:
        events += ep.push(np.full(512, p, dtype=np.float32), p)
    return events


def test_endpointer_basic_turn():
    ep = Endpointer(VadSettings(min_speech_ms=96, end_silence_ms=320, pre_roll_ms=160))
    ev = _run(ep, [0.0] * 20 + [0.9] * 30 + [0.0] * 12)
    kinds = [e.kind for e in ev]
    assert kinds == ["speech_start", "speech_end"]
    audio = ev[1].audio
    # 5 pre-roll + 30 speech frames + ~200 ms (6 frames) of trailing silence kept
    assert 35 * 512 <= audio.size <= 42 * 512


def test_endpointer_ignores_short_blips():
    ep = Endpointer(VadSettings(min_speech_ms=200, end_silence_ms=320))
    ev = _run(ep, [0.0] * 10 + [0.9] * 3 + [0.0] * 20)
    assert ev == []
    assert not ep.in_speech


def test_endpointer_brief_pause_does_not_end_turn():
    ep = Endpointer(VadSettings(min_speech_ms=96, end_silence_ms=640))
    ev = _run(ep, [0.9] * 20 + [0.0] * 10 + [0.9] * 20 + [0.0] * 25)
    assert [e.kind for e in ev] == ["speech_start", "speech_end"]


def test_endpointer_forced_end_on_long_speech():
    ep = Endpointer(VadSettings(min_speech_ms=64, max_utterance_s=2.0))
    ev = _run(ep, [0.9] * 200)
    kinds = [e.kind for e in ev]
    assert kinds.count("forced_end") >= 2
    assert ep.in_speech


def test_mic_blanks_startup_burst():
    """The first SETTLE_S of mic audio is zeroed (startup burst), later audio passes."""
    from voice_assistant.audio.capture import SETTLE_S, MicCapture
    from voice_assistant.audio.resample import StreamResampler

    mic = MicCapture()
    mic._resampler = StreamResampler(16000, 16000)
    mic._settle_left = int(SETTLE_S * 16000)
    for _ in range(40):  # 40 x 512 samples = 1.28 s of loud audio
        mic.q.put(np.full((512, 1), 0.9, dtype=np.float32))
    out = np.concatenate([mic.read() for _ in range(40)])
    cut = int(SETTLE_S * 16000)
    assert np.all(out[:cut] == 0)
    assert np.abs(out[cut + 200:]).mean() > 0.5
