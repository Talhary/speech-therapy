"""Weekly personalisation on the PC (CPU).

Only a small add-on layer is tuned: a new final layer on the base model's pooled features, initialised from the
base classifier and trained on the user's labelled clips mixed with public SEP-28k features. A fixed hold-out set
of the user's clips (never trained on) decides release: the new version replaces the old only if it scores higher.
Old versions are kept for rollback.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from . import audio, db, detector
from .config import BASE_MODEL_DIR, LABELS, MODELS_DIR, PERSONAL_DIR

log = logging.getLogger("stammer.personalize")
_running = threading.Lock()
FEAT_CACHE = MODELS_DIR / "user_feature_cache.npz"
MIN_HOLDOUT_LABELS = 10


def _labelled_clips() -> list[dict]:
    rows = db.q("SELECT * FROM clips WHERE labels_json IS NOT NULL ORDER BY id")
    return [r for r in rows if Path(r["path"]).exists()]


def _features(clips: list[dict]) -> np.ndarray:
    version = detector.base_meta().get("version", "?")
    cache: dict = {}
    if FEAT_CACHE.exists():
        z = np.load(FEAT_CACHE, allow_pickle=True)
        if str(z["version"]) == version:
            cache = dict(zip(z["ids"].tolist(), z["X"]))
    missing = [c for c in clips if c["id"] not in cache]
    if missing:
        wins = np.stack([audio.window(audio.load(Path(c["path"])), 0.0) for c in missing])
        feats = detector.pooled_base(wins)
        for c, f in zip(missing, feats):
            cache[c["id"]] = f
        ids = list(cache)
        np.savez(FEAT_CACHE, ids=np.array(ids), X=np.stack([cache[i] for i in ids]), version=version)
    return np.stack([cache[c["id"]] for c in clips])


def _targets(clips: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Partial labels: Y holds 0/1 where known, M masks unknown labels out of the loss and the scores."""
    Y = np.zeros((len(clips), len(LABELS)), np.float32)
    M = np.zeros_like(Y)
    for i, c in enumerate(clips):
        lab = json.loads(c["labels_json"])
        if lab.get("fluent"):
            M[i] = 1
            continue
        for k, l in enumerate(LABELS):
            if l in lab:
                Y[i, k] = float(lab[l])
                M[i, k] = 1
    return Y, M


def _f1(probs: np.ndarray, Y: np.ndarray, M: np.ndarray, thr: np.ndarray) -> dict:
    out = {}
    for k, l in enumerate(LABELS):
        m = M[:, k] > 0
        if m.sum() == 0:
            continue
        p = probs[m, k] >= thr[k]
        y = Y[m, k] > 0.5
        tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
        out[l] = {"f1": float(2 * tp / (2 * tp + fp + fn)) if (tp + fp + fn) else 1.0, "n": int(m.sum()),
                  "positives": int(y.sum())}
    out["macro_f1"] = float(np.mean([v["f1"] for v in out.values()])) if out else 0.0
    return out


def _tune_thresholds(probs: np.ndarray, Y: np.ndarray, M: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    thr = fallback.copy()
    for k in range(len(LABELS)):
        m = M[:, k] > 0
        if m.sum() < 10 or (Y[m, k] > 0.5).sum() < 3:
            continue
        best, best_t = -1.0, thr[k]
        for t in np.arange(0.1, 0.9, 0.025):
            p, y = probs[m, k] >= t, Y[m, k] > 0.5
            tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
            f = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 0
            if f > best:
                best, best_t = f, t
        thr[k] = best_t
    return thr


def _current_head() -> tuple[torch.nn.Linear, np.ndarray]:
    st = detector._load()
    if st["head"] is not None:
        return st["head"], st["thresholds"]
    return st["model"].classifier, st["thresholds"]


def retrain(reason: str = "manual") -> dict:
    if not _running.acquire(blocking=False):
        return {"status": "already_running"}
    try:
        return _retrain(reason)
    finally:
        _running.release()


def _retrain(reason: str) -> dict:
    if not detector.base_available():
        return {"status": "skipped", "reason": "No base detector installed yet."}
    clips = _labelled_clips()
    hold = [c for c in clips if c["holdout"] and c["source"] != "auto_confident"]
    train = [c for c in clips if not c["holdout"]]
    human = [c for c in train if c["source"] != "auto_confident"]
    auto = [c for c in train if c["source"] == "auto_confident"]
    auto = auto[: max(0, len(human) // 2)]  # cap self-labelled examples so the model cannot drift on its own
    train = human + auto
    if len(human) < 20:
        return {"status": "skipped", "reason": f"Need at least 20 labelled clips of your own; have {len(human)}."}

    Xu = _features(train)
    Yu, Mu = _targets(train)
    W = np.array([5.0 if c["source"] == "correction" else 3.0 if c["source"] != "auto_confident" else 1.0
                  for c in train], np.float32)
    pub = BASE_MODEL_DIR / "public_embeddings.npz"
    if pub.exists():
        z = np.load(pub)
        idx = np.random.default_rng(0).permutation(len(z["X"]))[:4000]
        Xp, Yp = z["X"][idx].astype(np.float32), z["Y"][idx].astype(np.float32)
        X = np.concatenate([Xu, Xp])
        Y = np.concatenate([Yu, Yp])
        M = np.concatenate([Mu, np.ones_like(Yp)])
        W = np.concatenate([W, np.ones(len(Xp), np.float32)])
    else:
        X, Y, M = Xu, Yu, Mu

    cur_head, cur_thr = _current_head()
    head = torch.nn.Linear(X.shape[1], len(LABELS))
    with torch.no_grad():  # start from the base classifier so version 1 begins where the base model is
        base_cls = detector._load()["model"].classifier
        head.weight.copy_(base_cls.weight)
        head.bias.copy_(base_cls.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=1e-3)
    Xt, Yt, Mt, Wt = map(torch.from_numpy, (X, Y, M, W))
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(300):
        opt.zero_grad()
        loss = (lossf(head(Xt), Yt) * Mt * Wt[:, None]).sum() / (Mt * Wt[:, None]).sum()
        loss.backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        thr = _tune_thresholds(torch.sigmoid(head(torch.from_numpy(Xu))).numpy(), Yu, Mu, cur_thr)

    result: dict = {"reason": reason, "train_user_clips": len(human), "train_auto_clips": len(auto),
                    "holdout_clips": len(hold)}
    promote = False
    if hold:
        Xh = _features(hold)
        Yh, Mh = _targets(hold)
        with torch.no_grad():
            new_scores = _f1(torch.sigmoid(head(torch.from_numpy(Xh))).numpy(), Yh, Mh, thr)
            old_scores = _f1(torch.sigmoid(cur_head(torch.from_numpy(Xh))).numpy(), Yh, Mh, cur_thr)
        result.update(new=new_scores, current=old_scores)
        if int(Mh.sum()) >= MIN_HOLDOUT_LABELS:
            promote = new_scores["macro_f1"] > old_scores["macro_f1"]
            result["decision"] = "promoted" if promote else "kept current version (new one did not score higher)"
        else:
            result["decision"] = f"not promoted: hold-out set too small ({int(Mh.sum())} labels, need {MIN_HOLDOUT_LABELS})"
    else:
        result["decision"] = "not promoted: no hold-out clips yet"

    vid = db.insert("model_versions", {"created_at": db.now(), "kind": "personal", "path": "",
                                       "metrics_json": db.jdump(result), "n_user_clips": len(human), "active": 0,
                                       "note": result["decision"]})
    vdir = PERSONAL_DIR / f"v{vid}"
    vdir.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), vdir / "head.pt")
    (vdir / "thresholds.json").write_text(json.dumps(dict(zip(LABELS, map(float, thr)))))
    db.update("model_versions", vid, {"path": str(vdir)})
    if promote:
        activate(vid)
    db.set_setting("last_retrain", db.now())
    result.update(status="done", version=vid)
    return result


def activate(version_id: int | None) -> None:
    """Make a personal version active (None = go back to the base model). Used for release and rollback."""
    db.ex("UPDATE model_versions SET active=0 WHERE kind='personal'")
    if version_id:
        db.ex("UPDATE model_versions SET active=1 WHERE id=?", (version_id,))
    detector.reload()


def weekly_due() -> bool:
    last = db.get_setting("last_retrain")
    if last and datetime.fromisoformat(last) > datetime.now(timezone.utc) - timedelta(days=7):
        return False
    since = last or "1970"
    new = db.one("SELECT COUNT(*) n FROM clips WHERE labels_json IS NOT NULL AND created_at > ? "
                 "AND source!='auto_confident'", (since,))["n"]
    return new >= 5


def scheduler_loop(stop: threading.Event) -> None:
    from .pipeline import prune_review_audio
    while not stop.is_set():
        try:
            prune_review_audio()
            if detector.base_available() and weekly_due():
                log.info("weekly retrain: %s", retrain("weekly"))
        except Exception:
            log.exception("scheduler tick failed")
        stop.wait(6 * 3600)
