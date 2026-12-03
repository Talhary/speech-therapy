"""Audio I/O. Everything is normalised to 16 kHz mono float32."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import SAMPLE_RATE

FFMPEG = shutil.which("ffmpeg")


def to_wav16k(src: Path, dst: Path) -> Path:
    """Convert any browser/phone recording (webm, ogg, m4a, mp3, wav) to 16 kHz mono PCM wav."""
    if not FFMPEG:
        raise RuntimeError("ffmpeg is not on PATH; it is needed to decode recordings.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-c:a", "pcm_s16le", str(dst)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[:400]}")
    return dst


def load(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz, got {sr}; convert with to_wav16k first")
    return wav


def save(path: Path, wav: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
    return path


def cut(wav: np.ndarray, start: float, end: float) -> np.ndarray:
    a = max(0, int(start * SAMPLE_RATE))
    b = min(len(wav), int(end * SAMPLE_RATE))
    return wav[a:b]


def window(wav: np.ndarray, center_start: float, length: float = 3.0) -> np.ndarray:
    """Exactly `length` seconds starting at center_start, zero-padded at the edges."""
    n = int(length * SAMPLE_RATE)
    a = int(center_start * SAMPLE_RATE)
    out = np.zeros(n, dtype=np.float32)
    seg = wav[max(0, a): max(0, a) + n]
    out[: len(seg)] = seg
    return out
