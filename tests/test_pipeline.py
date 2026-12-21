"""Pipeline tests with a fake STT engine (fast) and one real-model test (slow)."""
import threading
import time

import numpy as np
import pytest

from voice_assistant.config import Settings, SettingsStore
from voice_assistant.pipeline import ArraySource, ListeningPipeline, PipelineCallbacks
from voice_assistant.stt.engine import SttResult
from voice_assistant.stt.streaming import StreamingTranscriber


class FakeEngine:
    name = "fake"

    def __init__(self, delay=0.05):
        self.delay = delay
        self.calls = []

    def transcribe(self, audio, *, final):
        self.calls.append((audio.size, final))
        time.sleep(self.delay)
        return SttResult(f"{'final' if final else 'partial'} {audio.size / 16000:.1f}s", self.delay, audio.size / 16000)


def _collect(settings, audio, engine, realtime=False):
    updates, states, starts = [], [], []
    done = threading.Event()
    cb = PipelineCallbacks(
        on_transcript=updates.append, on_state=lambda s: (states.append(s), s == "idle" and done.set()),
        on_speech_start=starts.append,
    )
    src = ArraySource(audio, realtime=realtime)
    p = ListeningPipeline(settings, cb, engine_factory=lambda s: engine, source_factory=lambda s: src)
    p.start()
    assert src.finished.wait(30)
    time.sleep(0.3)
    p.stop()
    assert done.wait(10)
    return p, updates, states, starts


def test_pipeline_two_utterances_fake_engine(speech, quiet):
    audio = np.concatenate([quiet(0.5), speech("weather.wav"), quiet(1.2), speech("project.wav"), quiet(1.2)])
    p, updates, states, starts = _collect(Settings(), audio, FakeEngine())
    finals = [u for u in updates if u.final]
    assert len(starts) == 2
    assert [u.utt_id for u in finals] == [1, 2]
    assert states[0] == "loading" and "listening" in states and "hearing" in states and states[-1] == "idle"
    assert p.stats.summary()["final_count"] == 2


def test_partials_arrive_during_speech_realtime(speech, quiet):
    s = Settings()
    s.stt.partial_interval_ms = 300
    audio = np.concatenate([quiet(0.3), speech("project.wav"), quiet(1.0)])
    _, updates, _, _ = _collect(s, audio, FakeEngine(0.02), realtime=True)
    partials = [u for u in updates if not u.final]
    finals = [u for u in updates if u.final]
    assert len(partials) >= 3
    assert len(finals) == 1
    # no partial for an utterance is delivered after its final
    last_partial_idx = max(i for i, u in enumerate(updates) if not u.final)
    assert last_partial_idx < updates.index(finals[0])


def test_transcriber_partial_slot_is_latest_wins():
    eng = FakeEngine(delay=0.2)
    got = []
    t = StreamingTranscriber(eng, got.append)
    t.start()
    t.submit_partial(1, np.zeros(16000, np.float32))
    time.sleep(0.05)                        # engine is now busy with the first partial
    for n in (2, 3, 4):
        t.submit_partial(1, np.zeros(16000 * n, np.float32))
    time.sleep(0.6)
    t.stop()
    sizes = [c[0] for c in eng.calls]
    assert sizes == [16000, 64000]          # 2 s and 3 s requests were superseded


def test_final_preempts_pending_partial():
    eng = FakeEngine(delay=0.15)
    got = []
    t = StreamingTranscriber(eng, got.append)
    t.start()
    t.submit_partial(1, np.zeros(16000, np.float32))
    time.sleep(0.03)
    t.submit_partial(1, np.zeros(32000, np.float32))
    t.submit_final(1, np.zeros(48000, np.float32))
    time.sleep(0.6)
    t.stop()
    assert [u.final for u in got] == [True]  # first partial finished after final queued -> dropped


def test_stop_mid_sentence_still_transcribes(speech, quiet):
    audio = np.concatenate([quiet(0.3), speech("project.wav")[:16000 * 2]])  # cut mid-speech
    _, updates, _, _ = _collect(Settings(), audio, FakeEngine())
    assert any(u.final for u in updates)


def test_engine_error_is_reported_not_fatal(speech, quiet):
    class Boom(FakeEngine):
        def transcribe(self, audio, *, final):
            raise RuntimeError("model exploded")

    errors = []
    done = threading.Event()
    src = ArraySource(np.concatenate([quiet(0.3), speech("hello.wav"), quiet(1.0)]), realtime=False)
    cb = PipelineCallbacks(on_error=errors.append, on_state=lambda s: s == "idle" and done.set())
    p = ListeningPipeline(Settings(), cb, engine_factory=lambda s: Boom(), source_factory=lambda s: src)
    p.start()
    src.finished.wait(10)
    time.sleep(0.3)
    p.stop()
    assert done.wait(5)
    assert any("model exploded" in e for e in errors)


def test_settings_roundtrip(tmp_path):
    store = SettingsStore(tmp_path / "s.yaml")
    s = Settings()
    s.stt.model = "small.en"
    s.vad.end_silence_ms = 900
    s.audio.input_device = "Mic (WASAPI)"
    store.save(s)
    s2 = store.load()
    assert s2.stt.model == "small.en" and s2.vad.end_silence_ms == 900
    assert s2.audio.input_device == "Mic (WASAPI)"


def test_settings_survive_corrupt_file(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("stt: [unclosed", encoding="utf-8")
    s = SettingsStore(p).load()
    assert s.stt.model == Settings().stt.model


def test_settings_ignore_unknown_keys(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("stt:\n  model: tiny.en\n  bogus: 1\nnot_a_section: 3\n", encoding="utf-8")
    assert SettingsStore(p).load().stt.model == "tiny.en"


@pytest.mark.slow
def test_real_whisper_transcribes_fixture(speech, quiet):
    """End-to-end with the real tiny.en model (needs it downloaded once)."""
    s = Settings()
    s.stt.model = "tiny.en"
    from voice_assistant.stt.engine import FasterWhisperEngine

    audio = np.concatenate([quiet(0.4), speech("weather.wav"), quiet(1.2)])
    _, updates, _, _ = _collect(s, audio, FasterWhisperEngine(s.stt))
    finals = [u.text.lower() for u in updates if u.final]
    assert len(finals) == 1
    assert "weather" in finals[0] and "tomorrow" in finals[0]


def test_long_pause_between_sentences_splits_turns(speech, quiet):
    """hello.wav has a ~900 ms pause between sentences: longer than the 700 ms default."""
    audio = np.concatenate([quiet(0.3), speech("hello.wav"), quiet(1.0)])
    _, _, _, starts = _collect(Settings(), audio, FakeEngine())
    assert len(starts) == 2
    s = Settings()
    s.vad.end_silence_ms = 1200
    _, _, _, starts = _collect(s, audio, FakeEngine())
    assert len(starts) == 1


def test_hardware_defaults_small_gpu_goes_cpu_only():
    from voice_assistant.config import hardware_defaults

    assert hardware_defaults(Settings(), vram_mb=2048).assistant.num_gpu == 0
    assert hardware_defaults(Settings(), vram_mb=6144).assistant.num_gpu == -1
    assert hardware_defaults(Settings(), vram_mb=None).assistant.num_gpu == -1
    big = hardware_defaults(Settings(), vram_mb=6144).stt
    assert (big.model, big.device, big.compute_type) == ("small.en", "auto", "float16")
    assert hardware_defaults(Settings(), vram_mb=2048).stt.model == "tiny.en"


def test_speech_diagnostics_capture_and_retention(tmp_path):
    import json
    import wave
    from voice_assistant.audio.diagnostics import SpeechDiagnostics

    d = SpeechDiagnostics(tmp_path, limit=2)
    for i in range(3):
        d.capture(i, np.full(32000, 0.2, dtype=np.float32), np.full(16000, 0.1, dtype=np.float32),
                  'fake engine', {'pre_roll_ms': 300})
        d.transcript(i, f'utterance {i}', 42)
    d.close()
    records = sorted(tmp_path.glob('*.json'))
    assert len(records) == 2
    assert [json.loads(p.read_text())['transcript'] for p in records] == ['utterance 1', 'utterance 2']
    for record in records:
        with wave.open(str(tmp_path / (record.stem + '-mic.wav'))) as raw:
            assert raw.getnframes() == 32000
        with wave.open(str(tmp_path / (record.stem + '-stt.wav'))) as stt:
            assert stt.getnframes() == 16000


def test_pipeline_writes_matching_audio_and_transcript(tmp_path, monkeypatch, speech, quiet):
    import json
    monkeypatch.setenv('VA_DATA_DIR', str(tmp_path))
    s = Settings()
    s.audio.speech_diagnostics = True
    _collect(s, np.concatenate([quiet(1), speech('weather.wav'), quiet(1.2)]), FakeEngine())
    records = list((tmp_path / 'speech-diagnostics').glob('*.json'))
    assert len(records) == 1
    record = json.loads(records[0].read_text())
    assert record['transcript'].startswith('final ')
    assert (records[0].parent / (records[0].stem + '-mic.wav')).exists()
    assert (records[0].parent / (records[0].stem + '-stt.wav')).exists()
