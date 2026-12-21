"""Bounded, opt-in recordings for diagnosing speech capture and endpointing."""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import uuid
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class SpeechDiagnostics:
    """Save microphone context and exactly what was submitted to recognition off the audio thread."""

    def __init__(self, directory: Path, limit: int = 20):
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name != 'nt':
            self.path.chmod(0o700)
        self.limit = limit
        self.session = uuid.uuid4().hex[:12]
        self._queue = queue.Queue(maxsize=64)
        self._thread = threading.Thread(target=self._run, name='speech-diagnostics', daemon=True)
        self._thread.start()

    def _put(self, item):
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            log.warning('Speech diagnostics queue is full; skipping a record')

    def capture(self, utt_id, raw, submitted, engine, vad):
        self._put(('audio', utt_id, raw.copy(), submitted.copy(), engine, vad, time.time()))

    def transcript(self, utt_id, text, latency_ms):
        self._put(('text', utt_id, text, latency_ms))

    def close(self):
        try:
            self._queue.put(None, timeout=5)
        except queue.Full:
            log.warning('Speech diagnostics could not drain')
            return
        self._thread.join(timeout=10)

    def _stem(self, utt_id):
        return f'{self.session}-{utt_id:06d}'

    @staticmethod
    def _wav(path, audio):
        pcm = (np.clip(audio, -1, 1) * 32767).astype('<i2')
        with wave.open(str(path), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(pcm.tobytes())
        if os.name != 'nt':
            path.chmod(0o600)

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                kind, utt_id, *data = item
                stem = self._stem(utt_id)
                meta = self.path / f'{stem}.json'
                if kind == 'audio':
                    raw, submitted, engine, vad, ts = data
                    self._wav(self.path / f'{stem}-mic.wav', raw)
                    self._wav(self.path / f'{stem}-stt.wav', submitted)
                    meta.write_text(json.dumps({'timestamp': ts, 'utterance_id': utt_id, 'engine': engine,
                                                'vad': vad, 'sample_rate': 16000}, indent=2), encoding='utf-8')
                    if os.name != 'nt':
                        meta.chmod(0o600)
                    records = sorted(self.path.glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
                    for old in records[self.limit:]:
                        for suffix in ('.json', '-mic.wav', '-stt.wav'):
                            (self.path / (old.stem + suffix)).unlink(missing_ok=True)
                elif meta.exists():
                    text, latency = data
                    record = json.loads(meta.read_text(encoding='utf-8'))
                    record.update(transcript=text, latency_ms=latency)
                    meta.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
            except Exception:
                log.exception('Could not save speech diagnostic')
