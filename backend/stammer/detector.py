"""Step 3 - detect stammering events with the custom model.

The base model is trained on Kaggle (see training/) and unzipped into data/models/base. It is a Hugging Face
`AutoModelForAudioClassification` (WavLM / wav2vec 2.0) with 5 sigmoid outputs, plus `stammer_meta.json` holding
labels, tuned thresholds and test results. Personalisation (personalize.py) trains only a new final layer
("personal head") on the pooled features; the active head is used here if one has been promoted.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import torch

from . import db
from .config import BASE_MODEL_DIR, CPU_THREADS, HOP_S, LABELS, SAMPLE_RATE, WINDOW_S

torch.set_num_threads(CPU_THREADS)

_lock = threading.Lock()
_state: dict = {}


class DetectorUnavailable(RuntimeError):
    pass


def base_available() -> bool:
    return (BASE_MODEL_DIR / "config.json").exists() and (BASE_MODEL_DIR / "stammer_meta.json").exists()


def base_meta() -> dict:
    return json.loads((BASE_MODEL_DIR / "stammer_meta.json").read_text(encoding="utf-8"))


def _active_personal() -> dict | None:
    return db.one("SELECT * FROM model_versions WHERE kind='personal' AND active=1 ORDER BY id DESC LIMIT 1")


def _load():
    if not base_available():
        raise DetectorUnavailable(
            "No stammer detector installed yet. Train it with training/stammer_detector_kaggle.ipynb and unzip the "
            f"output into {BASE_MODEL_DIR}.")
    personal = _active_personal()
    key = (str(BASE_MODEL_DIR), personal["id"] if personal else None)
    if _state.get("key") == key:
        return _state
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    meta = base_meta()
    model = AutoModelForAudioClassification.from_pretrained(str(BASE_MODEL_DIR)).eval()
    fe = AutoFeatureExtractor.from_pretrained(str(BASE_MODEL_DIR))
    captured: dict = {}
    model.classifier.register_forward_hook(lambda m, inp, out: captured.__setitem__("pooled", inp[0].detach()))
    labels = meta["labels"]
    thresholds = np.array([meta["thresholds"][l] for l in labels], dtype=np.float32)
    head = None
    version = f"base:{meta.get('version', 'unknown')}"
    if personal:
        pdir = Path(personal["path"])
        head = torch.nn.Linear(model.classifier.in_features, len(labels))
        head.load_state_dict(torch.load(pdir / "head.pt", map_location="cpu"))
        head.eval()
        pt = json.loads((pdir / "thresholds.json").read_text())
        thresholds = np.array([pt[l] for l in labels], dtype=np.float32)
        version = f"personal:v{personal['id']}"
    _state.clear()
    _state.update(key=key, model=model, fe=fe, captured=captured, labels=labels, thresholds=thresholds,
                  head=head, version=version, meta=meta)
    return _state


def reload() -> None:
    with _lock:
        _state.clear()


def status() -> dict:
    if not base_available():
        return {"installed": False, "path": str(BASE_MODEL_DIR)}
    meta = base_meta()
    p = _active_personal()
    return {"installed": True, "base_version": meta.get("version"), "backbone": meta.get("backbone"),
            "base_test": meta.get("test_metrics"), "personal": dict(p) if p else None}


@torch.inference_mode()
def infer(windows: np.ndarray, batch: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """windows: [N, 48000] float32 -> (pooled [N, D], probs [N, 5]) using the active head."""
    with _lock:
        st = _load()
        pooled_all, probs_all = [], []
        for i in range(0, len(windows), batch):
            chunk = list(windows[i:i + batch])
            inputs = st["fe"](chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
            logits = st["model"](**inputs).logits
            pooled = st["captured"]["pooled"]
            if st["head"] is not None:
                logits = st["head"](pooled)
            pooled_all.append(pooled.numpy())
            probs_all.append(torch.sigmoid(logits).numpy())
        if not pooled_all:
            return np.zeros((0, 1), np.float32), np.zeros((0, len(LABELS)), np.float32)
        return np.concatenate(pooled_all), np.concatenate(probs_all)


@torch.inference_mode()
def pooled_base(windows: np.ndarray, batch: int = 8) -> np.ndarray:
    """Pooled features from the base model (head-independent) for personal-head training."""
    with _lock:
        st = _load()
        out = []
        for i in range(0, len(windows), batch):
            inputs = st["fe"](list(windows[i:i + batch]), sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
            st["model"](**inputs)
            out.append(st["captured"]["pooled"].numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


def thresholds() -> dict:
    st = _load()
    return dict(zip(st["labels"], st["thresholds"].tolist()))


def version() -> str:
    return _load()["version"]


def window_starts(regions: list[tuple[float, float]], total: float) -> list[float]:
    """3 s windows with 1 s hop covering each speech region (regions shorter than 3 s get one centred window)."""
    starts: list[float] = []
    for s, e in regions:
        if e - s <= WINDOW_S:
            starts.append(max(0.0, min((s + e) / 2 - WINDOW_S / 2, max(0.0, total - WINDOW_S))))
            continue
        t = s
        while t + WINDOW_S <= e + 0.5:
            starts.append(t)
            t += HOP_S
    return sorted(set(round(x, 2) for x in starts))


def merge_regions(segs: list[tuple[float, float]], gap: float = 0.6) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(segs):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def windows_to_events(starts: list[float], probs: np.ndarray) -> list[dict]:
    """Turn per-window probabilities into timed events, one run of positive windows per event.

    Overlapping positive windows narrow down where the event is: two consecutive positives share 2 s, so the
    event is placed in the shared part; longer runs are trimmed by 1 s on each side.
    """
    st = _load()
    thr = st["thresholds"]
    events = []
    for li, label in enumerate(st["labels"]):
        pos = [i for i in range(len(starts)) if probs[i, li] >= thr[li]]
        run: list[int] = []
        for i in pos + [None]:
            # extend the run while windows are consecutive; cap at 3 windows so a long stretch becomes several events
            if i is not None and run and len(run) < 3 and starts[i] - starts[run[-1]] <= HOP_S + 0.01:
                run.append(i)
                continue
            if run:
                s0, s1 = starts[run[0]], starts[run[-1]]
                if len(run) == 1:
                    a, b = s0, s0 + WINDOW_S
                elif len(run) == 2:
                    a, b = s1, s0 + WINDOW_S
                else:
                    a, b = s0 + 1.0, s1 + WINDOW_S - 1.0
                best = max(run, key=lambda k: probs[k, li])
                events.append({"label": label, "start": round(a, 2), "end": round(b, 2),
                               "prob": float(probs[best, li]), "window_start": starts[best]})
            run = [i] if i is not None else []
    return sorted(events, key=lambda e: e["start"])
