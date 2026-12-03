"""Step 1 - find the speech (Silero VAD)."""
from __future__ import annotations

import threading

import numpy as np
import torch

from .config import SAMPLE_RATE

_model = None
_lock = threading.Lock()


def _get():
    global _model
    with _lock:
        if _model is None:
            from silero_vad import load_silero_vad
            _model = load_silero_vad()
        return _model


def speech_segments(wav: np.ndarray, min_speech_s: float = 0.25, min_silence_s: float = 0.2) -> list[tuple[float, float]]:
    from silero_vad import get_speech_timestamps

    ts = get_speech_timestamps(
        torch.from_numpy(wav), _get(), sampling_rate=SAMPLE_RATE, return_seconds=True,
        min_speech_duration_ms=int(min_speech_s * 1000), min_silence_duration_ms=int(min_silence_s * 1000),
    )
    return [(float(t["start"]), float(t["end"])) for t in ts]
