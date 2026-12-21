import os
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("VA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VA_PHONE_OFF", "1")      # no real phone server in tests unless a test asks for one
    monkeypatch.setenv("VA_LOG_POLL_OFF", "1")   # no background polling of real laptops in tests


def load_wav(name: str) -> np.ndarray:
    with wave.open(str(FIXTURES / name), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return (pcm.astype(np.float32) / 32768.0)


def silence(seconds: float) -> np.ndarray:
    # faint noise floor, like a quiet room
    rng = np.random.default_rng(0)
    return (rng.standard_normal(int(16000 * seconds)) * 0.0005).astype(np.float32)


@pytest.fixture
def speech():
    return load_wav


@pytest.fixture
def quiet():
    return silence
