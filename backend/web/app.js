// Stammer Coach web client (no build step).
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const app = $("#app");
const LABELS = ["block", "prolongation", "sound_rep", "word_rep", "filler"];
const LABEL_NAMES = { block: "Block", prolongation: "Prolongation", sound_rep: "Sound repetition", word_rep: "Word repetition", filler: "Filler", fluent: "Fluent" };
const TECH_NAMES = { easy_onset: "Easy onset", light_contact: "Light contact", pacing: "Pacing", pausing: "Pausing", pull_out: "Pull-outs", cancellation: "Cancellations", breathing_reset: "Breathing reset" };
const MOODS = ["calm", "okay", "tired", "anxious", "stressed", "angry", "low", "happy"];
let STATUS = null;
let pollTimer = null;

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const isUrdu = (s) => /[\u0600-\u06FF]/.test(s || "");
const txt = (s) => `<span ${isUrdu(s) ? 'lang="ur"' : ""}>${esc(s)}</span>`;
const fmtDate = (iso) => new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const fmtS = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const labPill = (l) => `<span class="pill lab lab-${l}">${LABEL_NAMES[l] || l}</span>`;

async function api(path, opts = {}) {
  const o = { ...opts };
  if (o.json !== undefined) { o.method = o.method || "POST"; o.headers = { "Content-Type": "application/json" }; o.body = JSON.stringify(o.json); delete o.json; }
  const r = await fetch(path, o);
  if (!r.ok) {
    let d = r.statusText;
    try { const j = await r.json(); d = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(d);
  }
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r.text();
}
function toast(msg, ms = 4000) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(t._t); t._t = setTimeout(() => (t.hidden = true), ms); }
function busy(btn, on, label) { if (!btn) return; if (on) { btn._l = btn.innerHTML; btn.disabled = true; btn.innerHTML = label || "Working…"; } else { btn.disabled = false; btn.innerHTML = btn._l; } }
async function guard(btn, fn, label) { busy(btn, true, label); try { return await fn(); } catch (e) { toast(e.message, 7000); } finally { busy(btn, false); } }

// ------------------------------------------------------------------ recorder
class Recorder {
  constructor(el, { onDone, maxSeconds = 600, label = "Record", autoStart = false, autoStopSilence = 0 } = {}) {
    this.el = el; this.onDone = onDone; this.max = maxSeconds;
    this.autoStop = autoStopSilence; // seconds of silence after speech that end the take (0 = off)
    el.innerHTML = `<div class="recorder"><button class="mic" type="button">${label}</button>
      <div class="meter"><div></div></div><span class="timer">0:00</span><span class="small muted rec-note"></span></div>`;
    this.btn = $(".mic", el); this.bar = $(".meter > div", el); this.timer = $(".timer", el); this.note = $(".rec-note", el);
    this.btn.onclick = () => (this.mr ? this.stop() : this.start());
    this.note.textContent = "Not recording yet: press Record, speak, then press Stop.";
    if (autoStart) this.start();
  }
  async start() {
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } });
    } catch (e) { toast("Microphone not available: " + e.message); return; }
    const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/webm"].find((t) => MediaRecorder.isTypeSupported(t));
    this.mr = new MediaRecorder(this.stream, type ? { mimeType: type } : undefined);
    this.chunks = []; this.mr.ondataavailable = (e) => e.data.size && this.chunks.push(e.data);
    this.mr.start(250); this.t0 = Date.now();
    this.btn.classList.add("rec"); this.btn.textContent = "Stop";
    this.note.innerHTML = this.autoStop
      ? `<b style="color:var(--danger)">● Recording</b>: speak now. It stops by itself when you pause, or press Stop.`
      : `<b style="color:var(--danger)">● Recording</b>: speak now, then press Stop when you're done.`;
    const ctx = (this.ctx = new AudioContext()); const an = ctx.createAnalyser(); an.fftSize = 1024;
    ctx.createMediaStreamSource(this.stream).connect(an); const buf = new Uint8Array(an.fftSize);
    // Silence detection: learn the room's noise level in the first 0.4 s, then count speech above it.
    let noise = 0, noiseN = 0, voiced = 0, lastVoice = 0, lastT = Date.now();
    const tick = () => {
      if (!this.mr) return;
      an.getByteTimeDomainData(buf); let peak = 0, sq = 0;
      for (const v of buf) { const d = Math.abs(v - 128); peak = Math.max(peak, d); sq += d * d; }
      const rms = Math.sqrt(sq / buf.length) / 128, now = Date.now(), dt = (now - lastT) / 1000; lastT = now;
      this.bar.style.width = Math.min(100, (peak / 128) * 160) + "%";
      const s = (now - this.t0) / 1000; this.timer.textContent = fmtS(s);
      if (s >= this.max) return this.stop();
      if (this.autoStop) {
        if (s < 0.4) { noise += rms; noiseN++; }
        else if (rms > Math.max(0.02, (noise / Math.max(1, noiseN)) * 3)) { voiced += dt; lastVoice = now; }
        // Needs 0.3 s of speech first, so a slow start or a block before the first word doesn't end the take.
        if (voiced >= 0.3 && (now - lastVoice) / 1000 >= this.autoStop) return this.stop();
      }
      this.raf = requestAnimationFrame(tick);
    };
    tick();
  }
  stop() {
    if (!this.mr) return;
    const mr = this.mr; this.mr = null; cancelAnimationFrame(this.raf);
    mr.onstop = () => {
      this.stream.getTracks().forEach((t) => t.stop()); this.ctx.close();
      const blob = new Blob(this.chunks, { type: mr.mimeType || "audio/webm" });
      this.btn.classList.remove("rec"); this.btn.textContent = "Again"; this.bar.style.width = "0";
      const secs = (Date.now() - this.t0) / 1000;
      if (secs < 1) { this.note.textContent = "Too short — try again."; return; }
      this.note.textContent = `${fmtS(secs)} recorded`;
      this.onDone && this.onDone(blob, secs);
    };
    mr.stop();
  }
}
const blobForm = (blob, fields = {}) => {
  const fd = new FormData(); fd.append("file", blob, "recording.webm");
  for (const [k, v] of Object.entries(fields)) if (v !== undefined && v !== null && v !== "") fd.append(k, v);
  return fd;
};

// ------------------------------------------------------------------ shared widgets
function checkinFields(prefix = "ci") {
  return `<div class="fields">
    <div class="field"><label>How are you feeling?</label><select id="${prefix}-mood"><option value="">—</option>${MOODS.map((m) => `<option>${m}</option>`).join("")}</select></div>
    <div class="field"><label>Tension right now (1 calm – 5 very tense)</label><select id="${prefix}-tension"><option value="">—</option>${[1, 2, 3, 4, 5].map((n) => `<option>${n}</option>`).join("")}</select></div>
  </div>`;
}
const readCheckin = (prefix = "ci") => ({ mood: $(`#${prefix}-mood`)?.value || null, tension: $(`#${prefix}-tension`)?.value ? Number($(`#${prefix}-tension`).value) : null });
function tagFields() {
  return `<div class="fields">
    <div class="field"><label>Situation</label><input id="t-situation" list="dl-sit" placeholder="e.g. work meeting"></div>
    <div class="field"><label>Listener</label><input id="t-listener" list="dl-lis" placeholder="e.g. boss"></div>
    <div class="field"><label>Topic</label><input id="t-topic" placeholder="e.g. money"></div>
    <div class="field"><label>Emotion</label><select id="t-emotion"><option value="">—</option>${MOODS.map((m) => `<option>${m}</option>`).join("")}</select></div>
    <div class="field"><label>Language</label>${langSelect("t-language")}</div>
  </div>
  <datalist id="dl-sit"><option>home</option><option>work</option><option>phone call</option><option>shop</option><option>meeting</option><option>family gathering</option><option>practice</option></datalist>
  <datalist id="dl-lis"><option>family</option><option>friend</option><option>boss</option><option>colleague</option><option>stranger</option><option>shopkeeper</option><option>alone</option></datalist>`;
}
const readTags = () => ({ situation: $("#t-situation").value, listener: $("#t-listener").value, topic: $("#t-topic").value, emotion: $("#t-emotion").value, language: $("#t-language").value });
function langSelect(id, value) {
  const v = value || STATUS?.settings?.default_language || "en";
  return `<select id="${id}">${[["en", "English"], ["ur", "Urdu"], ["pothwari", "Pothwari"]].map(([k, n]) => `<option value="${k}" ${k === v ? "selected" : ""}>${n}</option>`).join("")}</select>`;
}
function breathe(el, cycles = 3, then) {
  el.innerHTML = `<div class="breathe"><div class="circle"></div><div class="phase" style="font-weight:600">Breathe in…</div>
    <div class="small muted">In for 4, out for 6. Shoulders down. ${cycles} slow breaths.</div></div>`;
  const c = $(".circle", el), p = $(".phase", el); let n = 0;
  const step = () => {
    if (n >= cycles) { p.textContent = "Well done. Take your time."; then && then(); return; }
    p.textContent = "Breathe in…"; c.animate([{ transform: "scale(.6)" }, { transform: "scale(1)" }], { duration: 4000, fill: "forwards", easing: "ease-in-out" });
    setTimeout(() => { p.textContent = "…and out, slowly"; c.animate([{ transform: "scale(1)" }, { transform: "scale(.6)" }], { duration: 6000, fill: "forwards", easing: "ease-in-out" }); }, 4000);
    n++; setTimeout(step, 10000);
  };
  step();
}
function feedbackCard(fb) {
  if (!fb) return "";
  if (fb.error) return `<div class="banner">${esc(fb.error)}</div>`;
  return `<div class="card"><h2>${txt(fb.headline)}</h2>
    <p>${txt(fb.what_happened)}</p>
    ${fb.likely_trigger ? `<p><b>Likely trigger:</b> ${txt(fb.likely_trigger)}</p>` : ""}
    ${(fb.try_next || []).length ? `<h3>Try next</h3><ul class="list-plain">${fb.try_next.map((t) => `<li>${txt(t)}</li>`).join("")}</ul>` : ""}
    ${fb.history_note ? `<p class="muted small" style="margin-top:10px">${txt(fb.history_note)}</p>` : ""}
    ${fb.calm_note ? `<div class="hint">${txt(fb.calm_note)}</div>` : ""}</div>`;
}
function lineChart(series, { height = 160, yLabel = "" } = {}) {
  // series: [{name, color, points:[{x: label, y: number|null}]}]
  const xs = series[0]?.points.map((p) => p.x) || [];
  if (!xs.length) return `<p class="muted">No data yet.</p>`;
  const W = 640, H = height, L = 36, B = 22, T = 10, R = 10;
  const ys = series.flatMap((s) => s.points.map((p) => p.y)).filter((v) => v != null);
  const ymax = Math.max(1, ...ys) * 1.15;
  const X = (i) => L + (xs.length === 1 ? (W - L - R) / 2 : (i * (W - L - R)) / (xs.length - 1));
  const Y = (v) => T + (H - T - B) * (1 - v / ymax);
  const grid = [0, 0.5, 1].map((f) => `<line x1="${L}" x2="${W - R}" y1="${Y(ymax * f / 1.15)}" y2="${Y(ymax * f / 1.15)}" stroke="var(--line)"/><text x="4" y="${Y(ymax * f / 1.15) + 4}">${(ymax * f / 1.15).toFixed(1)}</text>`).join("");
  const lines = series.map((s) => {
    const pts = s.points.map((p, i) => (p.y == null ? null : [X(i), Y(p.y)])).filter(Boolean);
    return `<polyline fill="none" stroke="${s.color}" stroke-width="2.5" points="${pts.map((p) => p.join(",")).join(" ")}"/>` + pts.map((p) => `<circle cx="${p[0]}" cy="${p[1]}" r="3.5" fill="${s.color}"/>`).join("");
  }).join("");
  const labels = xs.map((x, i) => (xs.length <= 8 || i % Math.ceil(xs.length / 8) === 0 ? `<text x="${X(i)}" y="${H - 6}" text-anchor="middle">${esc(x.slice(5))}</text>` : "")).join("");
  const legend = series.length > 1 ? `<div class="row small" style="margin-top:6px">${series.map((s) => `<span class="row" style="gap:4px"><span style="width:10px;height:10px;border-radius:2px;background:${s.color}"></span>${esc(s.name)}</span>`).join("")}</div>` : "";
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(yLabel)}">${grid}${lines}${labels}</svg>${legend}`;
}
const labColor = (l) => getComputedStyle(document.documentElement).getPropertyValue(`--c-${l}`).trim() || "#888";

// ------------------------------------------------------------------ pages
const pages = {};

pages.home = async () => {
  const [base, queue, recs] = await Promise.all([api("/api/baseline"), api("/api/review/queue?limit=3"), api("/api/recordings?limit=5")]);
  const s = STATUS;
  const banners = [];
  if (!s.coach.available) banners.push(`<div class="banner">Coaching is off: add <code>GOOGLE_GEMINI_API_KEY</code> to <code>D:\\speech\\.env</code> and restart.</div>`);
  if (!s.detector.installed) banners.push(`<div class="banner">The stammer detector isn't installed yet. Recordings still get voice measures, transcripts and coaching, but no stammer events. Train it with <code>training/stammer_detector_kaggle.ipynb</code> and unzip the result into <code>${esc(s.detector.path)}</code>.</div>`);
  if (!s.enrolled) banners.push(`<div class="banner info">Enrol your voice first so only your speech is analysed — <a href="#/baseline">Baseline → Enrol</a>.</div>`);
  if (s.warmup.state !== "ready") banners.push(`<div class="banner info">Loading speech models: ${esc(s.warmup.state)} ${esc(s.warmup.detail)}. The first start downloads them (about 1 GB).</div>`);
  const name = s.settings.user_name ? `, ${esc(s.settings.user_name)}` : "";
  app.innerHTML = `<h1>Today${name}</h1><p class="sub">Calm practice, a little pressure, and a review. Small steps count.</p>
  ${banners.join("")}
  <div class="grid">
    <div class="card"><h2>Guided session</h2><p class="muted">10–15 minutes of technique practice, picked from your results.</p><a class="btn primary" href="#/therapy">Start session</a></div>
    <div class="card"><h2>Pressure role-play</h2><p class="muted">Talk to a character who asks the hard questions. You set the level and can stop any time.</p><a class="btn primary" href="#/roleplay">Start role-play</a></div>
    <div class="card"><h2>Practice studio</h2><p class="muted">Read a passage written around your hard sounds, give a speech, or talk freely.</p><a class="btn" href="#/studio">Open studio</a></div>
  </div>
  <div class="grid" style="margin-top:14px">
    <div class="card"><div class="spread"><h2>Baseline week</h2>${base.day ? `<span class="pill">day ${base.day}</span>` : ""}</div>
      ${base.tasks.map((t) => `<div class="spread small" style="margin:4px 0"><span>${esc(t.title)}</span><span class="pill ${t.done >= t.per_week ? "ok" : ""}">${t.done}/${t.per_week}</span></div>`).join("")}
      <a class="btn sm" style="margin-top:8px" href="#/baseline">Open baseline</a></div>
    <div class="card"><h2>Questions for you</h2>
      ${queue.length ? `<p class="muted">${s.unsure_clips} clip${s.unsure_clips === 1 ? "" : "s"} where the detector wasn't sure. Each answer teaches it your voice.</p><a class="btn" href="#/review">Answer ${Math.min(5, s.unsure_clips)}</a>` : `<p class="muted">Nothing to check right now.</p>`}
      <h3 style="margin-top:14px">Evening review</h3><p class="muted small">A calm look back at today's recordings.</p>
      <button class="btn sm" id="dayrev">Review today</button><div id="dayrev-out"></div></div>
    <div class="card"><h2>Recent</h2>${recs.length ? recs.map((r) => `<div class="spread small" style="margin:6px 0"><a href="#/recording/${r.id}">${esc(r.title || r.kind)}</a><span class="muted">${r.status === "done" ? `${r.events} events` : esc(r.status)}</span></div>`).join("") : `<p class="muted">No recordings yet.</p>`}
      <a class="btn sm" href="#/recordings" style="margin-top:8px">Upload a recording</a></div>
  </div>`;
  $("#dayrev").onclick = (e) => guard(e.target, async () => {
    const r = await api("/api/day-review", { method: "POST" });
    $("#dayrev-out").innerHTML = `<div style="margin-top:10px"><b>${txt(r.headline)}</b><p>${txt(r.summary)}</p>${r.moments.length ? `<ul class="list-plain">${r.moments.map((m) => `<li>${txt(m)}</li>`).join("")}</ul>` : ""}<p>${txt(r.patterns)}</p>${r.try_tomorrow.length ? `<b>Tomorrow</b><ul class="list-plain">${r.try_tomorrow.map((m) => `<li>${txt(m)}</li>`).join("")}</ul>` : ""}</div>`;
  }, "Reviewing…");
};

pages.baseline = async () => {
  const b = await api("/api/baseline");
  app.innerHTML = `<h1>Baseline week</h1><p class="sub">A week of everyday recordings builds your first profile: your calm pace and pitch, your hard sounds, and which situations raise pressure.</p>
  ${b.started ? "" : `<div class="card"><p>Start the week when you're ready. Do the reading and free talk each day, and the conversations a few times across the week.</p><button class="btn primary" id="bstart">Start baseline week</button></div>`}
  <div class="card"><div class="spread"><h2>1. Enrol your voice</h2>${STATUS.enrolled ? `<span class="pill ok">enrolled</span>` : `<span class="pill warn">needed</span>`}</div>
    <p class="muted">Read this aloud in a quiet room, alone, for about 30–45 seconds. It teaches the app what your voice sounds like so other people's speech is discarded.</p>
    <div class="passage">${esc(b.reading_text)}</div><div id="enroll-rec" style="margin-top:12px"></div>
    ${STATUS.enroll_stats ? `<p class="small muted">Enrolled from ${STATUS.enroll_stats.segments} speech segments.</p>` : ""}</div>
  <div class="card"><h2>2. Daily reading</h2><p class="muted">Read at your normal pace. ${b.tasks[1].done}/7 done.</p>
    <div class="row"><label style="margin:0">Language</label><div style="width:140px">${langSelect("br-lang")}</div><button class="btn sm" id="br-new">New passage (AI)</button></div>
    <div class="passage" id="br-text" style="margin-top:10px">${esc(b.reading_text)}</div>
    ${checkinFields("br")}<div id="br-rec"></div></div>
  <div class="card"><h2>3. Free talk</h2><p class="muted">Talk for about 2 minutes about your day, a plan, or anything. ${b.tasks[2].done}/7 done.</p>
    <div class="row"><label style="margin:0">Language</label><div style="width:140px">${langSelect("bf-lang")}</div></div>${checkinFields("bf")}<div id="bf-rec"></div></div>
  <div class="card"><h2>4. Conversations</h2><p class="muted">Role-plays recorded as part of the baseline.</p>
    <div class="row">
      <a class="btn" href="#/roleplay?persona=stranger&level=1&baseline=1">Easy conversation (${b.tasks[3].done}/2)</a>
      <a class="btn" href="#/roleplay?persona=phone_caller&level=1&baseline=1">Mock phone call (${b.tasks[4].done}/2)</a>
      <a class="btn" href="#/roleplay?persona=relative&level=2&baseline=1">Mildly pressured (${b.tasks[5].done}/3)</a>
    </div></div>`;
  if ($("#bstart")) $("#bstart").onclick = (e) => guard(e.target, async () => { await api("/api/baseline/start", { method: "POST" }); route(); });
  new Recorder($("#enroll-rec"), {
    label: "Record", maxSeconds: 120, onDone: async (blob, secs) => {
      if (secs < 20) return toast("Please read for at least 20 seconds.");
      const fd = new FormData(); fd.append("files", blob, "enroll.webm");
      try { const r = await api("/api/enroll", { method: "POST", body: fd }); toast(`Voice enrolled (${r.segments} segments).`); await refreshStatus(); route(); } catch (e) { toast(e.message, 7000); }
    },
  });
  $("#br-new").onclick = (e) => guard(e.target, async () => {
    const lang = $("#br-lang").value === "ur" ? "ur" : "en";
    const m = await api("/api/practice/material", { json: { kind: "reading", language: lang } });
    const el = $("#br-text"); el.textContent = m.text; el.lang = isUrdu(m.text) ? "ur" : "en";
  }, "Writing…");
  const submit = (kind, prefix, langId, textEl) => async (blob) => {
    const ci = readCheckin(prefix);
    const r = await api("/api/recordings", { method: "POST", body: blobForm(blob, { kind, title: kind === "baseline_reading" ? "Baseline reading" : "Baseline free talk", language: $(`#${langId}`).value, situation: "practice", listener: "alone", prompt_text: textEl ? textEl.textContent : "", emotion: ci.mood, mood: ci.mood, tension: ci.tension }) });
    if (!b.started) await api("/api/baseline/start", { method: "POST" });
    location.hash = `#/recording/${r.id}`;
  };
  new Recorder($("#br-rec"), { onDone: submit("baseline_reading", "br", "br-lang", $("#br-text")) });
  new Recorder($("#bf-rec"), { maxSeconds: 300, onDone: submit("baseline_free_talk", "bf", "bf-lang") });
};

pages.therapy = async () => {
  const sessions = (await api("/api/sessions?limit=10")).filter((s) => s.kind === "therapy");
  app.innerHTML = `<h1>Guided sessions</h1><p class="sub">Today's technique is chosen from your results: what has helped you, your hard sounds, and recent sessions.</p>
  <div class="card" id="tsetup"><h2>Check in</h2>${checkinFields("ts")}
    <div class="row"><label style="margin:0">Practice language</label><div style="width:140px">${langSelect("ts-lang")}</div><button class="btn primary" id="tstart">Plan today's session</button></div></div>
  <div id="tsession"></div>
  <div class="card"><h2>Past sessions</h2>${sessions.length ? `<table><tr><th>Date</th><th>Technique</th><th>Summary</th></tr>${sessions.map((s) => `<tr><td>${fmtDate(s.created_at)}</td><td>${esc(TECH_NAMES[s.technique] || s.technique)}</td><td>${s.summary ? txt(s.summary.headline) : `<span class="muted">not finished</span>`}</td></tr>`).join("")}</table>` : `<p class="muted">None yet.</p>`}</div>`;
  $("#tstart").onclick = (e) => guard(e.target, async () => {
    const ci = readCheckin("ts"); const lang = $("#ts-lang").value === "ur" ? "ur" : "en";
    const r = await api("/api/therapy/start", { json: { language: lang, ...ci } });
    $("#tsetup").hidden = true; runTherapy(r.session_id, r.plan);
  }, "Planning…");
};

function runTherapy(sid, plan) {
  const el = $("#tsession");
  const flat = plan.exercises.flatMap((ex, ei) => ex.items.map((it, ii) => ({ ei, ii, it })));
  let pos = -1;
  el.innerHTML = `<div class="card"><div class="spread"><h2>${txt(plan.title)}</h2><span class="pill ok">${esc(TECH_NAMES[plan.technique] || plan.technique)}</span></div>
    <p class="muted">${txt(plan.why)}</p><p>${txt(plan.explanation)}</p><button class="btn primary" id="tgo">Begin</button></div><div id="titem"></div>
    <div class="stopbar"><button class="btn" id="tbreathe">Breathing reset</button><button class="btn stop" id="tend">End session</button></div>`;
  const next = () => {
    pos++;
    if (pos >= flat.length) return finish(false);
    const { ei, ii, it } = flat[pos]; const ex = plan.exercises[ei];
    $("#titem").innerHTML = `<div class="card"><div class="spread"><h3>${txt(ex.title)}</h3><span class="muted small">${pos + 1} / ${flat.length}</span></div>
      ${ii === 0 ? `<p class="muted">${txt(ex.instruction)}</p>` : ""}<div class="passage">${txt(it)}</div><div id="trec" style="margin-top:12px"></div><div id="tfb"></div></div>`;
    new Recorder($("#trec"), {
      maxSeconds: 90, autoStart: true, autoStopSilence: 2.5, onDone: async (blob) => {
        $("#tfb").innerHTML = `<p class="muted">Listening back…</p>`;
        try {
          const r = await api(`/api/therapy/${sid}/item`, { method: "POST", body: blobForm(blob, { item_text: it, exercise: ei, item: ii }) });
          const evs = r.analysis.events;
          $("#tfb").innerHTML = `<div style="margin-top:10px">${evs.length ? evs.map((e) => labPill(e.label) + (e.word ? ` <span class="small">${txt(e.word)}</span>` : "")).join(" ") : `<span class="pill ok">no stammer detected</span>`}
            ${r.analysis.detector !== "ok" ? `<span class="small muted"> (detector not installed)</span>` : ""}
            ${r.feedback && !r.feedback.error ? `<p>${txt(r.feedback.feedback)}</p><div class="hint">${txt(r.feedback.tip)}</div>` : r.feedback?.error ? `<div class="banner">${esc(r.feedback.error)}</div>` : ""}
            <div class="row" style="margin-top:8px"><button class="btn primary" id="tnext">Next</button><span class="small muted">or record again</span></div></div>`;
          $("#tnext").onclick = next;
        } catch (e) { $("#tfb").innerHTML = `<div class="banner err">${esc(e.message)}</div>`; }
      },
    });
  };
  const finish = async (early) => {
    $("#titem").innerHTML = `<div class="card"><p class="muted">Writing your session review…</p></div>`;
    try {
      const s = await api(`/api/therapy/${sid}/finish?stopped_early=${early}`, { method: "POST" });
      $("#titem").innerHTML = `<div class="card"><h2>${txt(s.headline)}</h2><p>${txt(s.summary)}</p><p><b>Technique:</b> ${txt(s.technique_effect)}</p><p><b>Next time:</b> ${txt(s.next_session)}</p>${plan.closing ? `<div class="hint">${txt(plan.closing)}</div>` : ""}</div>`;
    } catch (e) { $("#titem").innerHTML = `<div class="banner err">${esc(e.message)}</div>`; }
    $(".stopbar", el)?.remove(); $("#tgo")?.remove();
  };
  $("#tgo").onclick = (e) => { e.target.remove(); next(); };
  $("#tend").onclick = () => finish(true);
  $("#tbreathe").onclick = () => { const d = document.createElement("div"); d.className = "card"; $("#titem").prepend(d); breathe(d, 3); };
}

pages.studio = async () => {
  app.innerHTML = `<h1>Practice studio</h1><p class="sub">Material written around your hard sounds and words. Every recording is analysed and added to your profile.</p>
  <div class="card"><div class="fields">
      <div class="field"><label>Type</label><select id="s-kind"><option value="reading">Read a passage</option><option value="speech">Give a speech</option><option value="free_talk">Talk freely</option></select></div>
      <div class="field"><label>Language</label>${langSelect("s-lang")}</div>
      <div class="field"><label>Topic (optional)</label><input id="s-topic" placeholder="e.g. cricket, my job"></div>
    </div><button class="btn primary" id="s-gen">Write material</button> <button class="btn" id="s-skip">Skip — just record</button></div>
  <div id="s-work"></div>`;
  const work = (m) => {
    $("#s-work").innerHTML = `<div class="card">${m ? `<h2>${txt(m.title)}</h2><div class="passage">${txt(m.text)}</div><p class="small muted">${txt(m.note)}</p>` : ""}
      <h3>About this recording</h3>${tagFields()}${checkinFields("sc")}<div id="s-rec"></div></div>`;
    $("#t-language").value = $("#s-lang").value; $("#t-situation").value = "practice"; $("#t-listener").value = "alone";
    new Recorder($("#s-rec"), {
      maxSeconds: 600, onDone: async (blob) => {
        const ci = readCheckin("sc"); const kind = $("#s-kind").value;
        const r = await api("/api/recordings", { method: "POST", body: blobForm(blob, { kind, title: m?.title || LABEL_NAMES[kind] || kind, prompt_text: m?.text || "", ...readTags(), mood: ci.mood, tension: ci.tension }) });
        location.hash = `#/recording/${r.id}`;
      },
    });
  };
  $("#s-gen").onclick = (e) => guard(e.target, async () => {
    const lang = $("#s-lang").value === "ur" ? "ur" : "en";
    work(await api("/api/practice/material", { json: { kind: $("#s-kind").value, language: lang, topic: $("#s-topic").value || null } }));
  }, "Writing…");
  $("#s-skip").onclick = () => work(null);
};

pages.roleplay = async (params) => {
  const { personas, ladder } = await api("/api/roleplay/personas");
  const sessions = (await api("/api/sessions?limit=15")).filter((s) => s.kind === "roleplay");
  const p0 = params.get("persona") || "interviewer", l0 = Number(params.get("level") || 1), isBase = params.get("baseline") === "1";
  app.innerHTML = `<h1>Pressure role-play</h1><p class="sub">Practise staying in control when pressure arrives. You choose the level, and <b>Stop</b> ends it immediately.</p>
  <div class="card" id="rsetup">${isBase ? `<div class="banner info">This role-play counts toward your baseline week.</div>` : ""}
    <div class="fields"><div class="field"><label>Character</label><select id="r-persona">${Object.entries(personas).map(([k, v]) => `<option value="${k}" ${k === p0 ? "selected" : ""}>${esc(v)}</option>`).join("")}</select></div>
      <div class="field"><label>Language</label>${langSelect("r-lang")}</div></div>
    <div class="field"><label>Scenario details (optional)</label><input id="r-scn" placeholder="e.g. interview for a bank job; uncle asking why I'm not married"></div>
    <label>Difficulty</label><div class="ladder" id="r-ladder">${[1, 2, 3, 4, 5].map((n) => `<button type="button" data-l="${n}" class="${n === l0 ? "on" : ""}">${n}</button>`).join("")}</div>
    <p class="small muted" id="r-ldesc">${esc(ladder[l0])}</p>${checkinFields("rc")}
    <button class="btn primary" id="r-start">Start</button></div>
  <div id="rplay"></div>
  <div class="card"><h2>Past role-plays</h2>${sessions.length ? `<table><tr><th>Date</th><th>Character</th><th>Level</th><th></th></tr>${sessions.map((s) => `<tr><td>${fmtDate(s.created_at)}</td><td>${esc(personas[s.persona] || s.persona)}</td><td>${s.difficulty}</td><td>${s.summary ? txt(s.summary.headline) : ""}${s.stopped_early ? ` <span class="pill">stopped</span>` : ""}</td></tr>`).join("")}</table>` : `<p class="muted">None yet.</p>`}</div>`;
  let level = l0;
  $$("#r-ladder button").forEach((b) => (b.onclick = () => { level = Number(b.dataset.l); $$("#r-ladder button").forEach((x) => x.classList.toggle("on", x === b)); $("#r-ldesc").textContent = ladder[level]; }));
  $("#r-start").onclick = (e) => guard(e.target, async () => {
    const lang = $("#r-lang").value === "ur" ? "ur" : "en";
    const r = await api("/api/roleplay/start", { json: { persona: $("#r-persona").value, difficulty: level, language: lang, scenario: $("#r-scn").value || null, baseline: isBase, ...readCheckin("rc") } });
    $("#rsetup").hidden = true; runRoleplay(r, level, ladder);
  }, "Setting the scene…");
};

function runRoleplay(first, level, ladder) {
  const sid = first.session_id; let ended = false;
  $("#rplay").innerHTML = `<div class="card"><div class="bubbles" id="rb"></div><div id="rhint"></div><div id="rrec"></div><p class="small muted" id="rstate"></p></div>
    <div class="stopbar"><span class="small muted">Level</span><button class="btn sm" id="rdown">–</button><b id="rlvl">${level}</b><button class="btn sm" id="rup">+</button>
      <button class="btn" id="rbreathe">Breathing reset</button><button class="btn stop" id="rstop">Stop</button></div>`;
  const add = (who, text, meta = "") => { const d = document.createElement("div"); d.className = `bubble ${who}`; d.innerHTML = `${txt(text || "…")}${meta ? `<div class="meta">${meta}</div>` : ""}`; $("#rb").append(d); d.scrollIntoView({ block: "nearest" }); };
  const play = (url) => { const a = new Audio(url); a.play().catch(() => {}); return a; };
  const ai = (r) => { add("ai", r.reply); play(r.audio_url); $("#rhint").innerHTML = r.coach_hint ? `<div class="hint">${txt(r.coach_hint)}</div>` : ""; if (r.end_scene) $("#rstate").textContent = "The scene has reached a natural end — press Stop for your review, or keep going."; };
  ai(first);
  const rec = new Recorder($("#rrec"), {
    label: "Speak", maxSeconds: 120, onDone: async (blob) => {
      if (ended) return;
      $("#rstate").textContent = "Listening and replying… (analysis runs on this PC, about 10–20 s)"; rec.btn.disabled = true;
      try {
        const r = await api(`/api/roleplay/${sid}/turn`, { method: "POST", body: blobForm(blob) });
        const evs = r.analysis.events.map((e) => LABEL_NAMES[e.label] + (e.word ? ` (${e.word})` : "")).join(", ");
        add("user", r.user_text, [evs && `stammers: ${esc(evs)}`, r.analysis.tension != null && `tension ${r.analysis.tension}`].filter(Boolean).join(" · "));
        if (!ended) ai(r);
        $("#rstate").textContent = "";
      } catch (e) { $("#rstate").textContent = e.message; } finally { rec.btn.disabled = false; }
    },
  });
  const setLevel = async (n) => { if (n < 1 || n > 5) return; level = n; $("#rlvl").textContent = n; await api(`/api/roleplay/${sid}/level`, { json: { difficulty: n } }); toast(`Level ${n}: ${ladder[n]}`); };
  $("#rdown").onclick = () => setLevel(level - 1);
  $("#rup").onclick = () => setLevel(level + 1);
  $("#rbreathe").onclick = () => { const d = document.createElement("div"); d.className = "card"; $("#rplay").prepend(d); breathe(d, 3); };
  $("#rstop").onclick = async () => {
    ended = true; rec.stop(); const early = !/natural end/.test($("#rstate").textContent);
    $("#rplay").innerHTML = `<div class="card" id="rcalm"></div><div class="card" id="rreview"><p class="muted">Writing your review…</p></div>`;
    breathe($("#rcalm"), 3);
    try {
      const s = await api(`/api/roleplay/${sid}/stop?early=${early}`, { method: "POST" });
      $("#rreview").innerHTML = `<h2>${txt(s.headline)}</h2>
        ${s.what_went_well.length ? `<h3>What went well</h3><ul class="list-plain">${s.what_went_well.map((x) => `<li>${txt(x)}</li>`).join("")}</ul>` : ""}
        ${s.hard_moments.length ? `<h3>Pressure moments</h3><ul class="list-plain">${s.hard_moments.map((x) => `<li>${txt(x)}</li>`).join("")}</ul>` : ""}
        <h3>Calm toolkit</h3><p>${txt(s.calm_toolkit)}</p>
        ${s.try_next.length ? `<h3>Try next</h3><ul class="list-plain">${s.try_next.map((x) => `<li>${txt(x)}</li>`).join("")}</ul>` : ""}
        <p class="small muted">Suggested next level: ${s.suggest_level} — your choice.</p><a class="btn" href="#/roleplay">New role-play</a>`;
    } catch (e) { $("#rreview").innerHTML = `<div class="banner err">${esc(e.message)}</div>`; }
  };
}

pages.recordings = async () => {
  const recs = await api("/api/recordings?limit=100");
  app.innerHTML = `<h1>Recordings</h1><p class="sub">Everything analysed so far. You can also upload audio recorded elsewhere (phone voice memos of real conversations) for the evening review.</p>
  <div class="card"><h2>Upload a recording</h2><p class="small muted">Only your own voice is kept: other speakers are removed by the speaker check before anything is transcribed. Check local law before recording other people.</p>
    <input type="file" id="u-file" accept="audio/*,video/*" style="margin-bottom:10px">${tagFields()}<button class="btn primary" id="u-go">Upload and analyse</button></div>
  <div class="card"><table><tr><th>Date</th><th>Recording</th><th>Situation</th><th>Events</th><th>Status</th></tr>
  ${recs.map((r) => `<tr><td>${fmtDate(r.created_at)}</td><td><a href="#/recording/${r.id}">${esc(r.title || r.kind)}</a></td><td>${esc(r.situation || "")}</td><td>${r.status === "done" ? r.events : ""}</td><td>${r.status === "error" ? `<span class="pill warn">error</span>` : r.status === "done" ? "" : `<span class="pill">${esc(r.stage || r.status)}</span>`}</td></tr>`).join("")}</table></div>`;
  $("#u-go").onclick = (e) => guard(e.target, async () => {
    const f = $("#u-file").files[0]; if (!f) throw new Error("Choose a file first.");
    const fd = new FormData(); fd.append("file", f, f.name); fd.append("kind", "upload"); fd.append("title", f.name);
    for (const [k, v] of Object.entries(readTags())) if (v) fd.append(k, v);
    const r = await api("/api/recordings", { method: "POST", body: fd }); location.hash = `#/recording/${r.id}`;
  }, "Uploading…");
};

pages.recording = async (params, id) => {
  const r = await api(`/api/recordings/${id}`);
  if (r.status === "queued" || r.status === "processing") {
    app.innerHTML = `<h1>${esc(r.title || r.kind)}</h1><div class="card"><p>Analysing on this PC… <b>${esc(r.stage || r.status)}</b></p><p class="small muted">Speech detection → speaker check → stammer detection → voice measures → transcription → coaching. A few minutes of audio can take a few minutes on this laptop.</p></div>`;
    pollTimer = setTimeout(() => route(), 2500); return;
  }
  if (r.status === "error") { app.innerHTML = `<h1>${esc(r.title || r.kind)}</h1><div class="banner err">${esc(r.error)}</div><button class="btn" id="retry">Retry</button>`; $("#retry").onclick = (e) => guard(e.target, async () => { await api(`/api/recordings/${id}/retry`, { method: "POST" }); route(); }); return; }
  const m = r.metrics || {}, tr = r.transcript || {};
  const active = r.events.filter((e) => e.status === "active");
  const evWords = new Set(active.map((e) => e.word).filter(Boolean));
  const transcript = (tr.words || []).length ? tr.words.map((w) => evWords.has(w.word) ? `<span class="word-ev">${esc(w.word)}</span>` : esc(w.word)).join(" ") : esc(tr.text || "");
  app.innerHTML = `<div class="spread"><div><h1>${esc(r.title || r.kind)}</h1><p class="sub">${fmtDate(r.created_at)} · ${esc(r.language || "")} ${r.situation ? "· " + esc(r.situation) : ""} ${r.listener ? "· " + esc(r.listener) : ""} ${r.emotion ? "· " + esc(r.emotion) : ""}</p></div><button class="btn ghost sm" id="del">Delete</button></div>
  ${r.detector_version ? "" : `<div class="banner">No stammer detector installed, so no events were detected. Voice measures, transcript and coaching are below.</div>`}
  ${r.speaker_check === "not_enrolled" ? `<div class="banner info">Voice not enrolled — every voice in this recording was analysed. <a href="#/baseline">Enrol</a>.</div>` : `<p class="small muted">Speaker check: ${esc(r.speaker_check || "")}</p>`}
  ${feedbackCard(r.feedback)}
  <div class="card"><div class="spread"><h2>Timeline</h2><span class="small muted">${active.length} event${active.length === 1 ? "" : "s"}${m.rate_per_100_syll != null ? ` · ${m.rate_per_100_syll} per 100 syllables` : ""}</span></div>
    ${r.has_audio ? `<audio id="aud" controls src="/api/recordings/${id}/audio" style="width:100%"></audio>` : `<p class="small muted">Full audio deleted after the review window (event clips are kept).</p>`}
    <svg class="timeline" id="tl" viewBox="0 0 1000 90" preserveAspectRatio="none"></svg>
    ${r.has_audio && r.detector_version ? `<p class="small muted">Missed a stammer? Click the timeline where it happened.</p><div id="addev"></div>` : ""}
    <table style="margin-top:8px"><tr><th>Time</th><th>Type</th><th>Word</th><th>Confidence</th><th></th></tr>
    ${r.events.map((e) => `<tr style="${e.status === "rejected" ? "opacity:.45;text-decoration:line-through" : ""}"><td>${fmtS(e.start)}</td><td>${labPill(e.label)}</td><td>${txt(e.word || "")}${e.sound ? ` <span class="small muted">/${esc(e.sound)}/</span>` : ""}</td><td>${e.prob != null ? Math.round(e.prob * 100) + "%" : `<span class="pill">you</span>`}</td>
      <td class="row" style="gap:4px">${e.clip_id ? `<button class="btn sm" data-play="${e.clip_id}">▶</button>` : ""}${e.status === "active" ? `<button class="btn sm" data-ok="${e.id}">Right</button><button class="btn sm" data-no="${e.id}">Not a stammer</button><select data-re="${e.id}" style="width:auto;padding:4px"><option value="">Change type…</option>${LABELS.filter((l) => l !== e.label).map((l) => `<option value="${l}">${LABEL_NAMES[l]}</option>`).join("")}</select>` : ""}</td></tr>`).join("")}</table></div>
  <div class="grid">
    <div class="card"><h2>Voice measures</h2><table>
      <tr><td>Speech</td><td>${m.speech_seconds ?? "–"} s of ${m.duration ?? "–"} s</td></tr>
      <tr><td>Pace</td><td>${m.articulation_rate ?? "–"} syllables/s ${z(m.z?.rate)}</td></tr>
      <tr><td>Pitch</td><td>${m.pitch_median ?? "–"} Hz ${z(m.z?.pitch)}</td></tr>
      <tr><td>Loudness</td><td>${m.loudness ?? "–"} dB ${z(m.z?.loud)}</td></tr>
      <tr><td>Pauses</td><td>${m.pause_count ?? 0} (avg ${m.pause_mean ?? "–"} s) ${z(m.z?.pause)}</td></tr>
      <tr><td>Breath groups</td><td>${m.breath_group_mean ?? "–"} s ${z(m.z?.breath)}</td></tr>
      <tr><td>Tension</td><td>${m.tension ?? "<span class='muted'>needs calm baselines</span>"}</td></tr></table>
      <p class="small muted">Arrows compare with your calm baseline.</p></div>
    <div class="card"><h2>Transcript</h2>${tr.skipped ? `<p class="muted">${esc(tr.skipped)}</p>` : `<p ${tr.language === "ur" ? 'lang="ur"' : ""}>${transcript || '<span class="muted">No speech transcribed.</span>'}</p>`}
      ${r.prompt_text ? `<details><summary class="small muted">Text you were reading</summary><p>${txt(r.prompt_text)}</p></details>` : ""}</div>
  </div>
  <div class="card"><h2>Reflection</h2><p class="small muted">A microphone can't hear a word you avoided or the fear before a sentence. Tell the app.</p>
    <div class="fields"><div class="field"><label>Tension you felt (1–5)</label><select id="rf-t"><option value="">—</option>${[1, 2, 3, 4, 5].map((n) => `<option>${n}</option>`).join("")}</select></div>
    <div class="field"><label>Words you avoided (comma-separated)</label><input id="rf-a"></div>
    <div class="field"><label>Words you swapped</label><input id="rf-s"></div></div>
    <div class="field"><label>Note</label><textarea id="rf-n" rows="2"></textarea></div><button class="btn" id="rf-go">Save reflection</button></div>`;
  drawTimeline(r, m);
  $("#del").onclick = async () => { if (confirm("Delete this recording and its unlabelled clips?")) { await api(`/api/recordings/${id}`, { method: "DELETE" }); location.hash = "#/recordings"; } };
  $$("[data-play]").forEach((b) => (b.onclick = () => new Audio(`/api/clips/${b.dataset.play}/audio`).play()));
  $$("[data-ok]").forEach((b) => (b.onclick = () => guard(b, async () => { await api(`/api/events/${b.dataset.ok}/confirm`, { method: "POST" }); toast("Saved as a labelled clip."); })));
  $$("[data-no]").forEach((b) => (b.onclick = () => guard(b, async () => { await api(`/api/events/${b.dataset.no}/reject`, { method: "POST" }); route(); })));
  $$("[data-re]").forEach((s) => (s.onchange = async () => { if (!s.value) return; try { await api(`/api/events/${s.dataset.re}/relabel`, { json: { label: s.value } }); route(); } catch (e) { toast(e.message); } }));
  $("#rf-go").onclick = (e) => guard(e.target, async () => {
    await api("/api/self-reports", { json: { kind: "reflection", recording_id: Number(id), tension: $("#rf-t").value ? Number($("#rf-t").value) : null, avoided_words: $("#rf-a").value, swapped_words: $("#rf-s").value, note: $("#rf-n").value } });
    toast("Reflection saved.");
  });
};
const z = (v) => (v == null ? "" : `<span class="small ${Math.abs(v) >= 1 ? "" : "muted"}">${v > 0.3 ? "↑" : v < -0.3 ? "↓" : "≈"} ${v > 0 ? "+" : ""}${v}σ</span>`);

function drawTimeline(r, m) {
  const svg = $("#tl"); const dur = m.duration || r.duration || 1;
  const X = (t) => (t / dur) * 1000;
  const tl = m.timeline || []; const maxRate = Math.max(1, ...tl.map((p) => p.rate));
  const rateLine = tl.length ? `<polyline fill="none" stroke="var(--line)" stroke-width="2" vector-effect="non-scaling-stroke" points="${tl.map((p) => `${X(p.t)},${80 - (p.rate / maxRate) * 50}`).join(" ")}"/>` : "";
  const evs = r.events.filter((e) => e.status === "active").map((e) => `<rect x="${X(e.start)}" y="8" width="${Math.max(3, X(e.end) - X(e.start))}" height="20" rx="3" fill="${labColor(e.label)}" opacity=".85"><title>${LABEL_NAMES[e.label]} ${fmtS(e.start)} ${e.word || ""}</title></rect>`).join("");
  svg.innerHTML = `<rect x="0" y="0" width="1000" height="90" fill="transparent"/>${rateLine}${evs}<line id="cursor" x1="0" x2="0" y1="0" y2="90" stroke="var(--accent)" stroke-width="2" vector-effect="non-scaling-stroke"/>`;
  const aud = $("#aud");
  if (aud) aud.ontimeupdate = () => { const c = $("#cursor"); if (c) { c.setAttribute("x1", X(aud.currentTime)); c.setAttribute("x2", X(aud.currentTime)); } };
  svg.onclick = (ev) => {
    const box = svg.getBoundingClientRect(); const t = ((ev.clientX - box.left) / box.width) * dur;
    if (aud) { aud.currentTime = Math.max(0, t - 1.5); aud.play(); }
    const add = $("#addev"); if (!add) return;
    add.innerHTML = `<div class="row" style="margin-top:6px"><span class="small">Add a missed stammer at <b>${fmtS(t)}</b>:</span>${LABELS.map((l) => `<button class="btn sm" data-add="${l}">${LABEL_NAMES[l]}</button>`).join("")}</div>`;
    $$("[data-add]", add).forEach((b) => (b.onclick = () => guard(b, async () => { await api(`/api/recordings/${r.id}/events`, { json: { time: t, label: b.dataset.add } }); toast("Added and saved as a labelled clip."); route(); })));
  };
}

pages.review = async () => {
  const q = await api("/api/review/queue?limit=5");
  app.innerHTML = `<h1>Questions on unsure clips</h1><p class="sub">These are the 3-second moments the detector was least sure about. Listen and tick what you hear. Each answer teaches it the most about your voice.</p>
  ${q.length ? q.map((c) => `<div class="card" data-c="${c.id}"><div class="spread"><button class="btn" data-play="${c.id}">▶ Play</button><span class="small muted">${esc(c.language || "")} · model's guess: ${Object.entries(c.model_probs || {}).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([l, p]) => `${LABEL_NAMES[l]} ${Math.round(p * 100)}%`).join(", ")}</span></div>
    <div style="margin-top:10px">${[...LABELS, "fluent"].map((l) => `<label class="check"><input type="checkbox" value="${l}">${LABEL_NAMES[l]}</label>`).join("")}</div>
    <div class="row" style="margin-top:8px"><button class="btn primary sm" data-save="${c.id}">Save</button><button class="btn ghost sm" data-skip="${c.id}">Not sure — skip</button></div></div>`).join("") : `<div class="card"><p class="muted">Nothing to check. New questions appear after recordings are analysed.</p></div>`}`;
  $$("[data-play]").forEach((b) => (b.onclick = () => new Audio(`/api/clips/${b.dataset.play}/audio`).play()));
  $$("[data-save]").forEach((b) => (b.onclick = () => guard(b, async () => {
    const card = b.closest("[data-c]"); const labels = $$("input:checked", card).map((i) => i.value);
    if (!labels.length) throw new Error("Tick at least one box (or Fluent).");
    await api(`/api/clips/${b.dataset.save}/label`, { json: { labels } }); card.remove(); toast("Thanks — saved.");
  })));
  $$("[data-skip]").forEach((b) => (b.onclick = async () => { await api(`/api/clips/${b.dataset.skip}/skip`, { method: "POST" }); b.closest("[data-c]").remove(); }));
};

pages.progress = async () => {
  const { trend, profile: p, recent_14: r14 } = await api("/api/progress");
  const w = trend.weeks;
  const bars = (obj, colorOf) => { const max = Math.max(1e-6, ...Object.values(obj)); return `<div class="bars">${Object.entries(obj).map(([k, v]) => `<div class="bar"><span>${esc(LABEL_NAMES[k] || k)}</span><div class="track"><div class="fill" style="width:${(v / max) * 100}%;background:${colorOf(k)}"></div></div><span class="small">${typeof v === "number" ? (v < 1 ? Math.round(v * 100) + "%" : v) : v}</span></div>`).join("")}</div>`; };
  const trig = (dim, title) => { const t = p.trigger_map[dim] || {}; const rows = Object.entries(t).sort((a, b) => (b[1].rate_per_100_syll ?? 0) - (a[1].rate_per_100_syll ?? 0)); return rows.length ? `<h3 style="margin-top:12px">${title}</h3><table><tr><th></th><th>Recordings</th><th>Per 100 syll.</th><th>Tension</th></tr>${rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v.recordings}</td><td>${v.rate_per_100_syll ?? "–"}</td><td>${v.avg_tension ?? "–"}</td></tr>`).join("")}</table>` : ""; };
  const warnNames = { rate_z: "Pace before a stammer", pitch_z: "Pitch before a stammer", loud_z: "Loudness before a stammer", pause_before_s: "Gap before the stammer (s)" };
  app.innerHTML = `<h1>Progress</h1><p class="sub">Trends over weeks, by sound, situation and emotion. Events are automatic estimates plus your corrections.</p>
  <div class="grid">
    <div class="card"><div class="muted small">Stammers per 100 syllables, all time</div><div class="stat">${p.rate_per_100_syll ?? "–"}</div><div class="small muted">last 14 days: ${r14.rate_per_100_syll ?? "–"}</div></div>
    <div class="card"><div class="muted small">Speech analysed</div><div class="stat">${p.speech_minutes} min</div><div class="small muted">${p.recordings} recordings</div></div>
    <div class="card"><div class="muted small">Your corrections</div><div class="stat">${p.corrections}</div><div class="small muted">labelled clips teaching the detector</div></div>
  </div>
  <div class="card"><h2>Stammers per 100 syllables, by week</h2>${lineChart([{ name: "all", color: "var(--accent)", points: w.map((x) => ({ x: x.week, y: x.rate_per_100_syll })) }])}</div>
  <div class="card"><h2>By type</h2>${lineChart(LABELS.map((l) => ({ name: LABEL_NAMES[l], color: labColor(l), points: w.map((x) => ({ x: x.week, y: x.by_label[l] })) })))}</div>
  <div class="card"><h2>Average tension, by week</h2>${lineChart([{ name: "tension", color: "var(--warn)", points: w.map((x) => ({ x: x.week, y: x.avg_tension })) }])}</div>
  <div class="grid" style="margin-top:14px">
    <div class="card"><h2>Stammer pattern</h2>${bars(Object.fromEntries(LABELS.map((l) => [l, p.stammer_pattern[l].share])), labColor)}</div>
    <div class="card"><h2>Hard sounds</h2>${p.hard_sounds.length ? `<table><tr><th>Sound</th><th>Stammered</th><th>Said</th><th>Rate</th></tr>${p.hard_sounds.map((h) => `<tr><td>${txt(h.sound)}</td><td>${h.events}</td><td>${h.occurrences}</td><td>${h.rate != null ? Math.round(h.rate * 100) + "%" : "–"}</td></tr>`).join("")}</table>` : `<p class="muted">Needs detected events with transcripts.</p>`}
      ${p.name_stats ? `<p class="small">Your name (${esc(p.name_stats.name)}): ${p.name_stats.events} stammers in ${p.name_stats.occurrences} times said.</p>` : ""}</div>
    <div class="card"><h2>Hard words</h2>${p.hard_words.length ? p.hard_words.map((h) => `<span class="pill" style="margin:3px">${txt(h.word)} · ${h.events}</span>`).join("") : `<p class="muted">None yet.</p>`}
      ${p.self_reports.avoided_words.length ? `<h3 style="margin-top:12px">Words you avoided</h3>${p.self_reports.avoided_words.map(([w, n]) => `<span class="pill" style="margin:3px">${txt(w)} · ${n}</span>`).join("")}` : ""}</div>
  </div>
  <div class="card"><h2>Trigger map</h2>${trig("situation", "Situation")}${trig("listener", "Listener")}${trig("emotion", "Emotion")}${trig("topic", "Topic")}${trig("language", "Language")}</div>
  <div class="grid" style="margin-top:14px">
    <div class="card"><h2>Early warning signs</h2><p class="small muted">How your voice differs from calm in the 3 seconds before a stammer (σ = standard deviations from your calm baseline).</p>
      ${Object.keys(p.early_warning_signs).length ? `<table>${Object.entries(p.early_warning_signs).map(([k, v]) => `<tr><td>${esc(warnNames[k] || k)}</td><td>${v.mean_z > 0 ? "+" : ""}${v.mean_z}${k.endsWith("_z") ? "σ" : ""}</td><td class="muted small">${v.n} events</td></tr>`).join("")}</table>` : `<p class="muted">Needs calm baselines and detected events.</p>`}</div>
    <div class="card"><h2>Technique results</h2>${Object.keys(p.technique_results).length ? `<table><tr><th>Technique</th><th>Per 100 syll.</th><th>vs. no technique</th></tr>${Object.entries(p.technique_results).map(([k, v]) => `<tr><td>${esc(TECH_NAMES[k] || k)}</td><td>${v.rate_per_100_syll ?? "–"}</td><td>${v.reduction_vs_no_technique != null ? Math.round(v.reduction_vs_no_technique * 100) + "% fewer" : "–"}</td></tr>`).join("")}</table>` : `<p class="muted">Finish a few guided sessions.</p>`}</div>
    <div class="card"><h2>Calm baselines</h2>${p.baselines ? `<table><tr><td>Pace</td><td>${p.baselines.rate_mean} syll/s</td></tr><tr><td>Pitch</td><td>${p.baselines.pitch_mean} Hz</td></tr><tr><td>Pause</td><td>${p.baselines.pause_mean ?? "–"} s</td></tr><tr><td>From</td><td>${p.baselines.n_recordings} recordings</td></tr></table>` : `<p class="muted">Do the baseline reading and free talk.</p>`}</div>
  </div>
  <div class="card"><h2>Share with a therapist</h2><p class="muted">Opens a printable summary written from your data. This app works best alongside a speech therapist; a CBT therapist can help with the emotional side.</p><a class="btn" href="/api/export/therapist" target="_blank">Open summary</a></div>`;
};

pages.settings = async () => {
  const [s, mdl] = await Promise.all([api("/api/settings"), api("/api/model")]);
  const det = mdl.detector;
  app.innerHTML = `<h1>Settings</h1>
  <div class="card"><h2>You</h2><div class="fields">
    <div class="field"><label>Your name (tracked as a hard word)</label><input id="st-name" value="${esc(s.user_name)}"></div>
    <div class="field"><label>Feedback language</label><select id="st-fb"><option value="en" ${s.feedback_language === "en" ? "selected" : ""}>English</option><option value="ur" ${s.feedback_language === "ur" ? "selected" : ""}>Urdu</option></select></div>
    <div class="field"><label>Usual speaking language</label>${langSelect("st-lang", s.default_language)}</div>
    <div class="field"><label>Keep your (voice-only) audio for review, days</label><input id="st-ret" type="number" min="0" max="30" value="${s.review_retention_days}"></div></div>
    <p class="small muted">Recordings with other voices are deleted right after analysis. A copy with only your voice is kept for this many days so you can replay moments and add missed stammers; 0 deletes it immediately. 3-second clips you label are kept for training.</p>
    <button class="btn primary" id="st-save">Save</button></div>
  <div class="card"><h2>Stammer detector</h2>
    ${det.installed ? `<p>Base model: <b>${esc(det.base_version)}</b> (${esc(det.backbone)})</p>
      ${det.base_test ? `<p class="small muted">Public test (FluencyBank / SEP-28k-E test): ${esc(JSON.stringify(det.base_test))}</p>` : ""}
      <p>Active: <b>${det.personal ? "personal v" + det.personal.id : "base model"}</b></p>` : `<div class="banner">Not installed. Train it with <code>training/stammer_detector_kaggle.ipynb</code> on Kaggle, download the output zip, and unzip it into <code>${esc(mdl.base_dir)}</code>. Then press Reload.</div>`}
    <p class="small">Your labelled clips: <b>${mdl.labelled_clips}</b> (hold-out test set: ${mdl.holdout_clips}). Last retrain: ${mdl.last_retrain ? fmtDate(mdl.last_retrain) : "never"}. Retraining runs weekly by itself when there are new labels.</p>
    <div class="row"><button class="btn" id="m-reload">Reload model</button><button class="btn" id="m-retrain" ${det.installed ? "" : "disabled"}>Retrain now</button><button class="btn ghost" id="m-base" ${det.personal ? "" : "disabled"}>Use base model</button></div><div id="m-out" class="small" style="margin-top:8px"></div>
    ${mdl.versions.length ? `<h3 style="margin-top:14px">Personal versions</h3><table><tr><th>Version</th><th>Date</th><th>Your clips</th><th>Decision</th><th></th></tr>${mdl.versions.map((v) => `<tr><td>v${v.id} ${v.active ? `<span class="pill ok">active</span>` : ""}</td><td>${fmtDate(v.created_at)}</td><td>${v.n_user_clips}</td><td class="small">${esc(v.note)}${v.metrics?.new ? `<br>hold-out F1: new ${v.metrics.new.macro_f1.toFixed(2)} vs current ${v.metrics.current.macro_f1.toFixed(2)}` : ""}</td><td>${v.active ? "" : `<button class="btn sm" data-act="${v.id}">Use</button>`}</td></tr>`).join("")}</table>` : ""}</div>
  <div class="card"><h2>System</h2><table>
    <tr><td>Coaching</td><td>${STATUS.coach.available ? `<span class="pill ok">on</span> ${esc(STATUS.coach.provider)} · ${esc(STATUS.coach.model)}${STATUS.coach.fallbacks ? ` (fallbacks: ${esc(STATUS.coach.fallbacks.join(", "))})` : ""}` : `<span class="pill warn">off — set GOOGLE_GEMINI_API_KEY</span>`}</td></tr>
    <tr><td>Role-play voice</td><td>${esc(STATUS.tts)}</td></tr>
    <tr><td>Transcription</td><td>faster-whisper ${esc(STATUS.whisper_model)} (local)</td></tr>
    <tr><td>Voice enrolment</td><td>${STATUS.enrolled ? `<span class="pill ok">enrolled</span>` : `<a href="#/baseline">enrol</a>`}</td></tr>
    <tr><td>Models</td><td>${esc(STATUS.warmup.state)} ${esc(STATUS.warmup.detail)}</td></tr></table></div>`;
  $("#st-save").onclick = (e) => guard(e.target, async () => {
    await api("/api/settings", { json: { user_name: $("#st-name").value, feedback_language: $("#st-fb").value, default_language: $("#st-lang").value, review_retention_days: Number($("#st-ret").value) } });
    await refreshStatus(); toast("Saved.");
  });
  $("#m-reload").onclick = (e) => guard(e.target, async () => { await api("/api/model/reload", { method: "POST" }); await refreshStatus(); route(); });
  $("#m-base").onclick = (e) => guard(e.target, async () => { await api("/api/model/activate", { json: { version_id: null } }); route(); });
  $$("[data-act]").forEach((b) => (b.onclick = () => guard(b, async () => { await api("/api/model/activate", { json: { version_id: Number(b.dataset.act) } }); route(); })));
  $("#m-retrain").onclick = (e) => guard(e.target, async () => {
    await api("/api/model/retrain", { method: "POST" });
    const poll = async () => { const st = await api("/api/model/retrain"); if (st.running) { $("#m-out").textContent = "Retraining on this PC…"; return setTimeout(poll, 3000); } $("#m-out").textContent = JSON.stringify(st.result); setTimeout(route, 1500); };
    poll();
  });
};

// ------------------------------------------------------------------ router
async function refreshStatus() { STATUS = await api("/api/status"); }
async function route() {
  clearTimeout(pollTimer);
  const [path, qs] = (location.hash.slice(1) || "/").split("?");
  const parts = path.split("/").filter(Boolean);
  const name = parts[0] || "home";
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#/${name === "home" ? "" : name}`));
  const page = pages[name] || pages.home;
  try {
    if (!STATUS || name === "home" || name === "settings") await refreshStatus();
    await page(new URLSearchParams(qs || ""), parts[1]);
  } catch (e) { app.innerHTML = `<div class="banner err">${esc(e.message)}</div>`; }
}
window.addEventListener("hashchange", route);
route();
