"""Step 2 - keep only the user (ECAPA speaker verification against an enrolled voice)."""
from __future__ import annotations

import threading

import numpy as np
import torch

from . import audio, db
from .config import CACHE_DIR, ENROLL_DIR, SAMPLE_RATE, SPEAKER_THRESHOLD

_model = None
_lock = threading.Lock()
EMB_PATH = ENROLL_DIR / "voiceprint.npy"


def _get():
    global _model
    with _lock:
        if _model is None:
            from speechbrain.inference.speaker import EncoderClassifier
            kwargs = dict(source="speechbrain/spkrec-ecapa-voxceleb",
                          savedir=str(CACHE_DIR / "speechbrain" / "ecapa"), run_opts={"device": "cpu"})
            try:  # Windows cannot always create symlinks; copy files instead.
                from speechbrain.utils.fetching import LocalStrategy
                kwargs["local_strategy"] = LocalStrategy.COPY
            except ImportError:
                pass
            _model = EncoderClassifier.from_hparams(**kwargs)
        return _model


@torch.inference_mode()
def embed(wav: np.ndarray) -> np.ndarray:
    e = _get().encode_batch(torch.from_numpy(wav).unsqueeze(0)).squeeze().cpu().numpy()
    return e / (np.linalg.norm(e) + 1e-9)


def enrolled() -> np.ndarray | None:
    return np.load(EMB_PATH) if EMB_PATH.exists() else None


def enroll(wavs: list[np.ndarray]) -> dict:
    """Build the voiceprint from one or more clean recordings of the user alone."""
    from .vad import speech_segments

    embs = []
    for w in wavs:
        for s, e in speech_segments(w):
            if e - s >= 1.5:
                embs.append(embed(audio.cut(w, s, e)))
    if len(embs) < 3:
        raise ValueError("Need at least ~15 seconds of clear speech to enrol your voice.")
    vp = np.mean(embs, axis=0)
    vp /= np.linalg.norm(vp)
    np.save(EMB_PATH, vp)
    # Self-consistency gives a feel for how tight this voice is.
    sims = [float(np.dot(vp, e)) for e in embs]
    db.set_setting("enrolled_at", db.now())
    db.set_setting("enroll_stats", {"segments": len(embs), "mean_sim": float(np.mean(sims)),
                                    "min_sim": float(np.min(sims))})
    return {"segments": len(embs), "mean_similarity": float(np.mean(sims))}


def keep_user(wav: np.ndarray, segments: list[tuple[float, float]]) -> tuple[list[tuple[float, float]], str]:
    """Return the segments spoken by the enrolled user, plus a status string.

    Segments are split into <=3 s chunks and each is scored. Very short chunks (<0.8 s) carry too little
    voice to verify, so they inherit the decision of their nearest verified neighbour.
    """
    vp = enrolled()
    if vp is None:
        return segments, "not_enrolled"
    chunks: list[tuple[float, float]] = []
    for s, e in segments:
        t = s
        while t < e:
            chunks.append((t, min(e, t + 3.0)))
            t += 3.0
    decisions: list[bool | None] = []
    for s, e in chunks:
        if e - s < 0.8:
            decisions.append(None)
            continue
        decisions.append(float(np.dot(vp, embed(audio.cut(wav, s, e)))) >= SPEAKER_THRESHOLD)
    for i, d in enumerate(decisions):
        if d is None:
            neigh = [decisions[j] for j in (i - 1, i + 1) if 0 <= j < len(decisions) and decisions[j] is not None]
            decisions[i] = neigh[0] if neigh else True
    kept = [c for c, d in zip(chunks, decisions) if d]
    # merge touching chunks
    merged: list[list[float]] = []
    for s, e in kept:
        if merged and s - merged[-1][1] < 0.05:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    dropped = sum(1 for d in decisions if not d)
    return [(a, b) for a, b in merged], f"verified ({dropped} of {len(chunks)} chunks from other voices removed)"


def mask_others(wav: np.ndarray, kept: list[tuple[float, float]]) -> np.ndarray:
    """Silence everything that is not the user's speech, so it is never transcribed or stored."""
    out = np.zeros_like(wav)
    for s, e in kept:
        a, b = int(s * SAMPLE_RATE), int(e * SAMPLE_RATE)
        out[a:b] = wav[a:b]
    return out
