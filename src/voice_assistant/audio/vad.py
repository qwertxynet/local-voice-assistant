"""Streaming Silero VAD (v6 ONNX, bundled with faster-whisper).

Unlike faster-whisper's batch helper, this keeps the recurrent state and the
64-sample context between calls, so each 512-sample frame (32 ms @ 16 kHz)
can be scored as it arrives.
"""
from __future__ import annotations

import os

import numpy as np

FRAME = 512          # samples per frame at 16 kHz
CONTEXT = 64         # context samples prepended to every frame


def default_model_path() -> str:
    import faster_whisper

    return os.path.join(os.path.dirname(faster_whisper.__file__), "assets", "silero_vad_v6.onnx")


class StreamingVad:
    def __init__(self, model_path: str | None = None):
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self._session = onnxruntime.InferenceSession(
            model_path or default_model_path(), providers=["CPUExecutionProvider"], sess_options=opts
        )
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)

    def frame_probability(self, frame: np.ndarray) -> float:
        """Score exactly one 512-sample frame."""
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (FRAME,):
            raise ValueError(f"expected {FRAME} samples, got {frame.shape}")
        x = np.concatenate([self._context, frame])[None, :]
        out, self._h, self._c = self._session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._context = frame[-CONTEXT:].copy()
        return float(np.asarray(out).reshape(-1)[0])

    def process(self, audio: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Feed any amount of audio; returns (frame, probability) for each complete frame."""
        buf = np.concatenate([self._pending, np.asarray(audio, dtype=np.float32)])
        n = buf.size // FRAME
        results = []
        for i in range(n):
            frame = buf[i * FRAME:(i + 1) * FRAME]
            results.append((frame, self.frame_probability(frame)))
        self._pending = buf[n * FRAME:]
        return results
