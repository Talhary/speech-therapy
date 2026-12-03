"""Step 4 - measure tension: pace, pitch, loudness and pauses (Praat via parselmouth).

Syllables are counted from intensity peaks in voiced frames (after de Jong & Wempe, 2009). That works
from sound alone, so pace is measured the same way in English, Urdu and Pothwari.
"""
from __future__ import annotations

import numpy as np
import parselmouth
from scipy.signal import find_peaks

from .config import SAMPLE_RATE

STEP = 0.01  # seconds per analysis frame


def _tracks(wav: np.ndarray):
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=SAMPLE_RATE)
    pitch = snd.to_pitch(time_step=STEP, pitch_floor=75, pitch_ceiling=500)
    f0 = pitch.selected_array["frequency"]
    f0_t = pitch.xs()
    inten = snd.to_intensity(minimum_pitch=75, time_step=STEP)
    db = inten.values[0]
    db_t = inten.xs()
    return f0_t, f0, db_t, db


def _in_segments(t: np.ndarray, segs: list[tuple[float, float]]) -> np.ndarray:
    m = np.zeros(len(t), dtype=bool)
    for s, e in segs:
        m |= (t >= s) & (t < e)
    return m


def analyse(wav: np.ndarray, segs: list[tuple[float, float]]) -> dict:
    """Recording-level measures plus a 1-second timeline used for early-warning analysis."""
    duration = len(wav) / SAMPLE_RATE
    speech_s = float(sum(e - s for s, e in segs))
    if speech_s < 0.5:
        return {"duration": duration, "speech_seconds": speech_s, "syllables": 0, "timeline": []}
    f0_t, f0, db_t, dbv = _tracks(wav)
    speech_db = _in_segments(db_t, segs)
    voiced_at_db = np.interp(db_t, f0_t, (f0 > 0).astype(float)) > 0.5

    # Syllable nuclei: intensity peaks, >=2 dB prominence, above (median speech intensity - 2 dB), voiced.
    floor = np.median(dbv[speech_db]) - 2.0 if speech_db.any() else -np.inf
    peaks, _ = find_peaks(dbv, prominence=2.0, distance=int(0.08 / STEP))
    nuclei = np.array([p for p in peaks if speech_db[p] and voiced_at_db[p] and dbv[p] >= floor], dtype=int)
    syll_times = db_t[nuclei] if len(nuclei) else np.array([])

    voiced = (f0 > 0) & _in_segments(f0_t, segs)
    f0v = f0[voiced]
    pitch_median = float(np.median(f0v)) if len(f0v) else None
    pitch_range = float(np.percentile(f0v, 90) - np.percentile(f0v, 10)) if len(f0v) > 10 else None
    loudness = float(np.mean(dbv[speech_db])) if speech_db.any() else None

    gaps = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]
    pauses = [g for g in gaps if 0.15 <= g <= 3.0]
    runs = []  # breath groups: speech stretches between pauses >= 0.15 s
    cur_s, cur_e = segs[0]
    for s, e in segs[1:]:
        if s - cur_e < 0.15:
            cur_e = e
        else:
            runs.append(cur_e - cur_s)
            cur_s, cur_e = s, e
    runs.append(cur_e - cur_s)

    # 1-second timeline over 3-second context windows
    timeline = []
    t = 0.0
    while t < duration:
        a, b = max(0.0, t - 1.5), min(duration, t + 1.5)
        sp = sum(max(0.0, min(e, b) - max(s, a)) for s, e in segs)
        if sp >= 0.5:
            n_syl = int(((syll_times >= a) & (syll_times < b)).sum())
            vm = voiced & (f0_t >= a) & (f0_t < b)
            dm = speech_db & (db_t >= a) & (db_t < b)
            timeline.append({"t": round(t, 1), "rate": round(n_syl / sp, 2),
                             "pitch": round(float(np.median(f0[vm])), 1) if vm.any() else None,
                             "loud": round(float(np.mean(dbv[dm])), 1) if dm.any() else None})
        t += 1.0

    return {
        "duration": round(duration, 2),
        "speech_seconds": round(speech_s, 2),
        "syllables": int(len(syll_times)),
        "articulation_rate": round(len(syll_times) / speech_s, 2),   # syllables per second of speech
        "pitch_median": pitch_median and round(pitch_median, 1),
        "pitch_range": pitch_range and round(pitch_range, 1),
        "loudness": loudness and round(loudness, 1),
        "pause_count": len(pauses),
        "pause_mean": round(float(np.mean(pauses)), 2) if pauses else None,
        "pauses_per_min": round(len(pauses) / (speech_s / 60), 2),
        "breath_group_mean": round(float(np.mean(runs)), 2),
        "timeline": timeline,
    }


def zscores(m: dict, base: dict | None) -> dict:
    """Compare a recording (or a moment) with the user's calm baselines."""
    if not base:
        return {}
    out = {}
    for k, bk in (("articulation_rate", "rate"), ("pitch_median", "pitch"), ("loudness", "loud"),
                  ("pause_mean", "pause"), ("breath_group_mean", "breath")):
        v, mu, sd = m.get(k), base.get(f"{bk}_mean"), base.get(f"{bk}_sd")
        if v is not None and mu is not None and sd:
            out[bk] = round((v - mu) / sd, 2)
    return out


def tension_score(z: dict) -> float | None:
    """0 = calm baseline. Faster pace, higher pitch, louder voice, shorter pauses and breaths push it up."""
    if not z:
        return None
    parts = [max(0.0, z.get("rate", 0)), max(0.0, z.get("pitch", 0)), max(0.0, z.get("loud", 0)),
             max(0.0, -z.get("pause", 0)), max(0.0, -z.get("breath", 0))]
    return round(float(np.mean(parts)), 2)
