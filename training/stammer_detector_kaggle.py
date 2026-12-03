# %% [markdown]
# # Stammer Coach - train the stammer detector (Kaggle, free GPU)
#
# **Before running:** in the notebook sidebar set *Accelerator = GPU T4 x2* (or P100) and turn *Internet = On*
# (needs a phone-verified Kaggle account). Then *Run All*. It takes about 1-2 hours:
# downloading the podcast audio (~25-40 min), cutting clips, training WavLM (~30-50 min), testing, exporting.
#
# What it does (the spec's training plan, steps 1-3):
# 1. Downloads SEP-28k labels + the SEP-28k-E speaker-separated splits, and FluencyBank, from the official repos.
# 2. Downloads the original podcast audio from the URLs in those repos (some old links are dead - the notebook
#    reports exactly how much it got) and cuts the labelled 3-second clips.
# 3. Fine-tunes `microsoft/wavlm-base-plus` with 5 sigmoid outputs (block, prolongation, sound repetition,
#    word repetition, filler) on the SEP-28k-E train split, picks the best epoch on dev, tunes per-type thresholds.
# 4. Tests on the SEP-28k-E test split and on FluencyBank (speakers it has never heard), per event type.
# 5. Exports `/kaggle/working/stammer_detector.zip`. Download it and unzip into `D:\speech\data\models\base`.
#
# Licence note: SEP-28k-E is licensed for non-commercial use; the audio copyright stays with the podcast owners.
# This is fine for a personal app; check every licence before the app is ever sold.

# %%
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.0,<=5.23.0", "soundfile"], check=True)

# %%
import io, json, os, time, zipfile, shutil, random, concurrent.futures as cf
from pathlib import Path
import numpy as np, pandas as pd, requests, torch, torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

SEED = 13
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
WORK = Path("/kaggle/working"); TMP = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else Path("/tmp/stammer")
TMP.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
assert DEV == "cuda", "Turn on a GPU accelerator in the notebook settings."

BACKBONE = "microsoft/wavlm-base-plus"
LABELS = ["block", "prolongation", "sound_rep", "word_rep", "filler"]
COLS = ["Block", "Prolongation", "SoundRep", "WordRep", "Interjection"]
SR, CLIP = 16000, 48000

# %% [markdown]
# ## 1. Labels and splits

# %%
APPLE = "https://raw.githubusercontent.com/apple/ml-stuttering-events-dataset/main/"
EXT = "https://raw.githubusercontent.com/th-nuernberg/ml-stuttering-events-dataset-extended/main/"
def get_csv(url, **kw):
    r = requests.get(url, timeout=60); r.raise_for_status()
    return r.text
def read_episodes(text):
    rows = [l.split(", ") for l in text.strip().splitlines()]
    return pd.DataFrame([{"url": r[2].strip(), "Show": r[3].strip(), "EpId": r[4].strip()} for r in rows if len(r) >= 5])

sep_eps = read_episodes(get_csv(APPLE + "SEP-28k_episodes.csv"))
fb_eps = read_episodes(get_csv(APPLE + "fluencybank_episodes.csv"))
sep_ext = pd.read_csv(io.StringIO(get_csv(EXT + "SEP-28k-Extended_clips.csv")), dtype={"EpId": str})
fb_lab = pd.read_csv(io.StringIO(get_csv(APPLE + "fluencybank_labels.csv")), dtype={"EpId": str}, skipinitialspace=True)
for df in (sep_ext, fb_lab):
    df["Show"] = df["Show"].astype(str).str.strip(); df["EpId"] = df["EpId"].astype(str).str.strip()
print(len(sep_eps), "SEP episodes,", len(fb_eps), "FluencyBank episodes")
print(len(sep_ext), "SEP-28k-E clips; splits:", sep_ext["SEP28k-E"].value_counts().to_dict())
print(len(fb_lab), "FluencyBank clips")

# %% [markdown]
# ## 2. Download audio and cut clips
# Each episode is fetched, decoded to 16 kHz mono with ffmpeg, cut into its labelled clips, and the full file is
# deleted straight away (the raw audio would be ~32 GB).

# %%
UA = {"User-Agent": "Mozilla/5.0 (research download; SEP-28k replication)"}

def fetch_episode(url, dest):
    with requests.get(url, headers=UA, timeout=120, stream=True, allow_redirects=True) as r:
        r.raise_for_status()
        ct = r.headers.get("content-type", "")
        if "text/html" in ct:
            raise RuntimeError(f"got HTML instead of audio ({ct})")
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(dest), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True)
    dest.unlink(missing_ok=True)
    if pcm.returncode != 0 or not pcm.stdout:
        raise RuntimeError("ffmpeg could not decode: " + pcm.stderr.decode()[:200])
    return np.frombuffer(pcm.stdout, dtype=np.int16)

def process(ep, labels, tag):
    key = f"{ep.Show}_{ep.EpId}"
    out = TMP / tag / f"{key}.npz"
    if out.exists():
        return key, "cached", int(np.load(out)["clips"].shape[0])
    rows = labels[(labels.Show == ep.Show) & (labels.EpId == ep.EpId)]
    if rows.empty:
        return key, "no_labels", 0
    try:
        wav = fetch_episode(ep.url, TMP / f"dl_{key}")
    except Exception as e:
        return key, f"fail: {type(e).__name__}: {str(e)[:120]}", 0
    clips, ids = [], []
    for r in rows.itertuples():
        a, b = int(r.Start), int(r.Stop)
        seg = wav[a:b]
        if len(seg) < CLIP * 0.9:
            continue
        c = np.zeros(CLIP, np.int16); c[:min(CLIP, len(seg))] = seg[:CLIP]
        clips.append(c); ids.append(int(r.ClipId))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, clips=np.stack(clips) if clips else np.zeros((0, CLIP), np.int16), ids=np.array(ids),
             show=np.array(ep.Show), ep=np.array(ep.EpId))
    return key, "ok", len(clips)

def download_all(eps, labels, tag, workers=12):
    stats = {}
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(process, ep, labels, tag) for ep in eps.itertuples()]
        for i, f in enumerate(cf.as_completed(futs)):
            k, s, n = f.result(); stats[k] = (s, n)
            if i % 25 == 0:
                print(f"{tag}: {i+1}/{len(futs)} episodes, {time.time()-t0:.0f}s")
    ok = {k: v for k, v in stats.items() if v[0] in ("ok", "cached")}
    print(f"{tag}: {len(ok)}/{len(eps)} episodes downloaded, {sum(v[1] for v in ok.values())} clips")
    fails = [(k, v[0]) for k, v in stats.items() if v[0].startswith("fail")]
    for k, s in fails[:10]:
        print("  ", k, s)
    if len(fails) > 10:
        print(f"   ... and {len(fails)-10} more failures")
    return stats

sep_stats = download_all(sep_eps, sep_ext, "sep")
fb_stats = download_all(fb_eps, fb_lab, "fb")

# %%
def load_split(tag, labels):
    X, rows = [], []
    lab = labels.set_index(["Show", "EpId", "ClipId"])
    for f in sorted((TMP / tag).glob("*.npz")):
        z = np.load(f)
        show, ep = str(z["show"]), str(z["ep"])
        for c, cid in zip(z["clips"], z["ids"]):
            key = (show, ep, int(cid))
            if key in lab.index:
                X.append(c); rows.append(lab.loc[key] if not isinstance(lab.loc[key], pd.DataFrame) else lab.loc[key].iloc[0])
    if not X:  # e.g. FluencyBank audio now sits behind a TalkBank login
        print(f"{tag}: no clips matched labels, skipping")
        return np.zeros((0, CLIP), np.int16), pd.DataFrame(columns=labels.columns)
    return np.stack(X), pd.DataFrame(rows).reset_index(drop=True)

Xs, Ls = load_split("sep", sep_ext)
Xf, Lf = load_split("fb", fb_lab)

def usable(L):
    m = np.ones(len(L), bool)
    for c in ("NoSpeech", "PoorAudioQuality", "Music", "DifficultToUnderstand"):
        if c in L:
            m &= L[c].fillna(0).values < 2
    return m

def targets(L):
    return (L[COLS].fillna(0).values / 3.0).astype(np.float32)

m = usable(Ls); Xs, Ls = Xs[m], Ls[m]
mf = usable(Lf); Xf, Lf = Xf[mf], Lf[mf]
Ys, Yf = targets(Ls), targets(Lf)
split = Ls["SEP28k-E"].values
tr, dv, te = (split == "train"), (split == "dev"), (split == "test")
print("usable clips  train", tr.sum(), " dev", dv.sum(), " test", te.sum(), " fluencybank", len(Xf))
print("positive rate (>=2 of 3 annotators), train:", dict(zip(LABELS, (Ys[tr] >= 0.66).mean(0).round(3))))

# %% [markdown]
# ## 3. Fine-tune WavLM

# %%
fe = AutoFeatureExtractor.from_pretrained(BACKBONE)
model = AutoModelForAudioClassification.from_pretrained(
    BACKBONE, num_labels=len(LABELS), problem_type="multi_label_classification",
    id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
model.freeze_feature_encoder()
model.to(DEV)

class Clips(torch.utils.data.Dataset):
    def __init__(self, X, Y, aug=False): self.X, self.Y, self.aug = X, Y, aug
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        x = self.X[i].astype(np.float32) / 32768.0
        if self.aug:
            x = x * np.random.uniform(0.6, 1.4) + np.random.randn(len(x)).astype(np.float32) * np.random.uniform(0, 0.004)
            x = np.roll(x, np.random.randint(-1600, 1600))
        return x, self.Y[i]

def collate(b):
    xs, ys = zip(*b)
    inp = fe(list(xs), sampling_rate=SR, return_tensors="pt", padding=True)
    return inp["input_values"], torch.tensor(np.stack(ys))

BS, EPOCHS = 32, 6
dl_tr = torch.utils.data.DataLoader(Clips(Xs[tr], Ys[tr], aug=True), BS, shuffle=True, collate_fn=collate, num_workers=2, drop_last=True)
pos = (Ys[tr] >= 0.5).mean(0)
pos_weight = torch.tensor(np.clip((1 - pos) / np.maximum(pos, 1e-3), 1, 8), dtype=torch.float32, device=DEV)
head_params = [p for n, p in model.named_parameters() if n.startswith(("projector", "classifier"))]
body_params = [p for n, p in model.named_parameters() if not n.startswith(("projector", "classifier")) and p.requires_grad]
opt = torch.optim.AdamW([{"params": body_params, "lr": 3e-5}, {"params": head_params, "lr": 1e-3}], weight_decay=0.01)
total = EPOCHS * len(dl_tr)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-5, 1e-3], total_steps=total, pct_start=0.1)
scaler = torch.amp.GradScaler()
lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

@torch.no_grad()
def predict(X, bs=64):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xs = [x.astype(np.float32) / 32768.0 for x in X[i:i+bs]]
        inp = fe(xs, sampling_rate=SR, return_tensors="pt", padding=True)["input_values"].to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.sigmoid(model(input_values=inp).logits.float()).cpu().numpy())
    return np.concatenate(out)

def scores(P, Y, thr):
    res = {}
    for k, l in enumerate(LABELS):
        y = Y[:, k] >= 0.66; p = P[:, k] >= thr[k]
        tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
        res[l] = {"f1": round(float(2*tp/(2*tp+fp+fn)) if tp+fp+fn else 0.0, 3),
                  "precision": round(float(tp/(tp+fp)) if tp+fp else 0.0, 3),
                  "recall": round(float(tp/(tp+fn)) if tp+fn else 0.0, 3), "positives": int(y.sum())}
    res["macro_f1"] = round(float(np.mean([res[l]["f1"] for l in LABELS])), 3)
    return res

def tune(P, Y):
    thr = []
    for k in range(len(LABELS)):
        y = Y[:, k] >= 0.66; best, bt = -1, 0.5
        for t in np.arange(0.05, 0.95, 0.01):
            p = P[:, k] >= t; tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
            f = 2*tp/(2*tp+fp+fn) if tp+fp+fn else 0
            if f > best: best, bt = f, t
        thr.append(float(round(bt, 2)))
    return np.array(thr)

best_f1, best_state = -1, None
for ep in range(EPOCHS):
    model.train(); t0 = time.time(); run = 0.0
    for step, (x, y) in enumerate(dl_tr):
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = lossf(model(input_values=x).logits.float(), y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        run += loss.item()
    Pd = predict(Xs[dv]); thr = tune(Pd, Ys[dv]); s = scores(Pd, Ys[dv], thr)
    print(f"epoch {ep+1}: loss {run/len(dl_tr):.4f}  dev macro-F1 {s['macro_f1']}  ({time.time()-t0:.0f}s)  "
          + "  ".join(f"{l}:{s[l]['f1']}" for l in LABELS))
    if s["macro_f1"] > best_f1:
        best_f1, best_state = s["macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)

# %% [markdown]
# ## 4. Test on speakers the model has never heard

# %%
Pd = predict(Xs[dv]); THR = tune(Pd, Ys[dv])
test_sep = scores(predict(Xs[te]), Ys[te], THR)
test_fb = scores(predict(Xf), Yf, THR) if len(Xf) else None
print("thresholds:", dict(zip(LABELS, THR)))
print("SEP-28k-E test:", json.dumps(test_sep, indent=1))
print("FluencyBank:", json.dumps(test_fb, indent=1))

# %% [markdown]
# ## 5. Export for the app
# `public_embeddings.npz` holds pooled features + soft labels for a sample of public training clips. The app mixes
# them with your own labelled clips during weekly personalisation so it adapts to your voice without forgetting.

# %%
captured = {}
h = model.classifier.register_forward_hook(lambda m, i, o: captured.__setitem__("p", i[0].detach().float().cpu()))
idx = np.random.default_rng(SEED).permutation(np.where(tr)[0])[:6000]
feats = []
with torch.no_grad():
    model.eval()
    for i in range(0, len(idx), 64):
        xs = [Xs[j].astype(np.float32) / 32768.0 for j in idx[i:i+64]]
        inp = fe(xs, sampling_rate=SR, return_tensors="pt", padding=True)["input_values"].to(DEV)
        model(input_values=inp); feats.append(captured["p"].numpy())
h.remove()

OUT = WORK / "stammer_detector"; shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir()
model.to("cpu").float().save_pretrained(OUT); fe.save_pretrained(OUT)
np.savez_compressed(OUT / "public_embeddings.npz", X=np.concatenate(feats).astype(np.float16).astype(np.float32), Y=Ys[idx])
meta = {
    "version": time.strftime("%Y%m%d-%H%M"), "backbone": BACKBONE, "labels": LABELS,
    "thresholds": dict(zip(LABELS, map(float, THR))),
    "test_metrics": {"sep28k_e_test_macro_f1": test_sep["macro_f1"], "fluencybank_macro_f1": test_fb and test_fb["macro_f1"]},
    "test_detail": {"sep28k_e_test": test_sep, "fluencybank": test_fb},
    "dev_macro_f1": best_f1,
    "data": {"sep_episodes_ok": sum(1 for v in sep_stats.values() if v[0] in ("ok", "cached")), "sep_episodes_total": len(sep_eps),
             "fb_episodes_ok": sum(1 for v in fb_stats.values() if v[0] in ("ok", "cached")), "fb_episodes_total": len(fb_eps),
             "train_clips": int(tr.sum()), "dev_clips": int(dv.sum()), "test_clips": int(te.sum()), "fluencybank_clips": len(Xf)},
    "target": "a label is positive when at least 2 of 3 annotators marked it",
}
(OUT / "stammer_meta.json").write_text(json.dumps(meta, indent=2))
with zipfile.ZipFile(WORK / "stammer_detector.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in OUT.iterdir():
        z.write(f, f.name)
print(json.dumps(meta["test_metrics"], indent=1))
print("Download /kaggle/working/stammer_detector.zip (Output tab) and unzip it into D:\\speech\\data\\models\\base")
