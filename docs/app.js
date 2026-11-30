// Listen-Propose-Verify walk-through. All numbers come from data/examples.json (exported from the paper's run).
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
let EX = [], cur = null, arm = "both", audio = null, peaks = null, raf = 0;

const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const norm = (w) => w.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[^a-z0-9ñ]/g, "");
const fmt = (x, d = 1) => (x === null || x === undefined ? "–" : (x > 0 ? "+" : "") + x.toFixed(d));

// word-level LCS diff: returns tokens of b with a flag "changed" (not matched in a)
function diff(a, b) {
  const A = a.split(/\s+/).filter(Boolean), B = b.split(/\s+/).filter(Boolean);
  const n = A.length, m = B.length, L = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    L[i][j] = norm(A[i]) === norm(B[j]) && norm(B[j]) ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out = []; let i = 0, j = 0;
  while (j < m) {
    if (i < n && norm(A[i]) === norm(B[j]) && norm(B[j])) { out.push([B[j], false]); i++; j++; }
    else if (i < n && L[i + 1][j] >= L[i][j + 1]) i++;
    else { out.push([B[j], !!norm(B[j])]); j++; }
  }
  return out;
}
const marked = (a, b, cls) => diff(a, b).map(([w, c]) => (c ? `<mark class="${cls}">${esc(w)}</mark>` : esc(w))).join(" ");

function step(n) {
  $$("#stepper li").forEach((li) => {
    const k = +li.dataset.step;
    li.classList.toggle("cur", k === n);
    li.classList.toggle("done", k < n);
  });
  for (let k = 1; k <= 5; k++) $("#s" + k).classList.toggle("hidden", k > n);
  if (n > 1) $("#s" + n).scrollIntoView({ behavior: "smooth", block: "start" });
}

function inArm(c, a) {
  if (a === "both") return true;
  return c.from.includes(a === "memory" ? "memory" : "language model");
}
function decide(c, a) {
  const [dl, cm] = cur.arms[a];
  const spot = c.s === null ? null : c.s > cm;
  const fit = c.delta > dl, expl = c.ddel > 0;
  return { spot, fit, expl, ok: (spot === null || spot) && fit && expl, dl, cm };
}

// ---------- step 1
async function loadAudio() {
  if (audio) { audio.pause(); cancelAnimationFrame(raf); }
  audio = new Audio(cur.audio);
  $("#play").innerHTML = "&#9654;";
  audio.onended = () => { $("#play").innerHTML = "&#9654;"; cancelAnimationFrame(raf); drawWave(0); };
  peaks = null; drawWave(0);
  try {
    const buf = await (await fetch(cur.audio)).arrayBuffer();
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const dec = await ctx.decodeAudioData(buf);
    const ch = dec.getChannelData(0), N = 160, step = Math.floor(ch.length / N);
    peaks = Array.from({ length: N }, (_, i) => {
      let mx = 0; for (let k = i * step; k < (i + 1) * step; k++) mx = Math.max(mx, Math.abs(ch[k]));
      return mx;
    });
    const top = Math.max(...peaks) || 1; peaks = peaks.map((p) => p / top);
    ctx.close();
  } catch (e) { peaks = null; }
  drawWave(0);
}
function drawWave(frac) {
  const cv = $("#wave"), dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
  const P = peaks || Array.from({ length: 160 }, (_, i) => 0.25 + 0.2 * Math.sin(i / 3));
  const bw = w / P.length;
  P.forEach((p, i) => {
    g.fillStyle = i / P.length <= frac ? "#2f5e9e" : "#9fb6d6";
    const bh = Math.max(2, p * (h - 8));
    g.fillRect(i * bw + 1, (h - bh) / 2, Math.max(1, bw - 2), bh);
  });
}
function tick() { if (audio && !audio.paused) { drawWave(audio.currentTime / audio.duration); raf = requestAnimationFrame(tick); } }

// ---------- step 2
function renderPropose() {
  $$(".opt").forEach((b) => b.classList.toggle("on", b.dataset.arm === arm));
  $("#pmem").classList.toggle("off", arm === "llm");
  $("#pllm").classList.toggle("off", arm === "memory");
  $("#memtext").textContent = `${cur.memory_size.toLocaleString()} entries from the records of other sitting days. ` +
    `The verifier spots every entry not already in the transcript and keeps the 8 that the audio reads best.`;
  $("#llmlist").innerHTML = cur.llm_suggestions.length
    ? cur.llm_suggestions.map((p) => `<li><s>${esc(p.wrong)}</s> &rarr; <b>${esc(p.correct)}</b></li>`).join("")
    : "<li>no suggestion</li>";
  const tray = $("#tray"); tray.innerHTML = "";
  cur.candidates.filter((c) => inArm(c, arm)).forEach((c, i) => {
    const s = document.createElement("span");
    const llmOnly = !c.from.includes("memory");
    s.className = "chip" + (llmOnly ? " llm" : "");
    s.style.animationDelay = i * 0.12 + "s";
    s.title = "from the " + c.from.join(" and the ");
    s.textContent = c.term;
    tray.appendChild(s);
  });
  resetVerify();
}

// ---------- step 3
function resetVerify() {
  $("#ctc").classList.add("hidden"); $("#loading").classList.add("hidden");
  $("#go4").classList.add("hidden"); $("#vernote").textContent = ""; $("#runctc").disabled = false;
  for (let k = 4; k <= 5; k++) $("#s" + k).classList.add("hidden");
  const [dl, cm] = cur.arms[arm]; $("#cmin").textContent = cm; $("#dlt").textContent = dl;
}
function runCTC() {
  $("#runctc").disabled = true;
  $("#loading").classList.remove("hidden");
  setTimeout(() => {
    $("#loading").classList.add("hidden");
    const tb = $("#ctc tbody"); tb.innerHTML = ""; $("#ctc").classList.remove("hidden");
    const cs = cur.candidates.filter((c) => inArm(c, arm));
    // apply accepted edits best Delta first, skipping overlaps (as LPV does)
    const taken = [], applied = new Set();
    cs.map((c) => [c, decide(c, arm)]).filter(([, d]) => d.ok).sort((x, y) => y[0].delta - x[0].delta)
      .forEach(([c]) => {
        const [a, b] = c.span;
        if (!taken.some(([x, y]) => a < y && x < b)) { taken.push([a, b]); applied.add(c); }
      });
    cs.forEach((c, i) => setTimeout(() => {
      const d = decide(c, arm);
      const mark = (v) => (v === null ? '<span class="na">n/a</span>' : v ? '<span class="ok">&#10003;</span>' : '<span class="no">&#10007;</span>');
      const why = [];
      if (d.spot === false) why.push(`audio does not read it (s below ${d.cm})`);
      if (!d.fit) why.push("does not fit the audio better than the original");
      if (!d.expl) why.push("does not beat deleting the words");
      let dec = d.ok ? (applied.has(c) ? "accepted" : "accepted, but overlaps a better edit") : "rejected";
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><b>${esc(c.term)}</b></td><td>${esc(c.from.join(" + "))}${c.direct_substitution ? " (direct)" : ""}</td>` +
        `<td>${esc(c.replaces)}</td><td>${mark(d.spot)} ${c.s === null ? "" : c.s.toFixed(1)}</td>` +
        `<td>${mark(d.fit)} ${fmt(c.delta)}</td><td>${mark(d.expl)} ${fmt(c.ddel)}</td>` +
        `<td><span class="dec ${d.ok ? "acc" : "rej"}">${dec}</span>${why.length ? `<span class="why">${esc(why.join("; "))}</span>` : ""}</td>`;
      tb.appendChild(tr);
      if (i === cs.length - 1) {
        const n = cs.filter((x) => decide(x, arm).ok).length;
        $("#vernote").textContent = `${n} of ${cs.length} candidates pass all three checks. ` +
          (n ? "The accepted edit is written into the transcript." : "No edit passes, so the transcript is left as it was.");
        $("#go4").classList.remove("hidden");
      }
    }, 380 * i));
  }, 1400);
}

// ---------- steps 4-5
function renderEdit() {
  const after = cur.repaired[arm];
  $("#before").innerHTML = marked(after, cur.H, "diff");
  $("#after").innerHTML = marked(cur.H, after, "good");
  $("#blind").innerHTML = marked(cur.H, cur.repaired.unverified_llm, after === cur.repaired.unverified_llm ? "good" : "bad");
  const en = cur.english[arm];
  $("#enbefore").innerHTML = marked(en, cur.english.plain, "diff");
  $("#enafter").innerHTML = marked(cur.english.plain, en, "good");
  $("#enblind").innerHTML = marked(cur.english.plain, cur.english.unverified_llm,
    en === cur.english.unverified_llm ? "good" : "bad");
  toggleBlind();
  const changed = after !== cur.H;
  const extra = {
    arancel: "The term reaches the audience: the English now says “the tariff reduction”.",
    cicaa: "The record's CICAA scores too low in the audio and is rejected; the language model's ICAT fits the frames and replaces the non-word ICAD.",
    pepinos: "Leaving the sentence alone is the right outcome: without the check, the language model would have turned the cucumbers into peppers.",
  }[cur.id];
  $("#verdict").textContent = (changed ? "LPV repaired the transcript. " : "No edit passed the acoustic check, so the transcript is unchanged. ") +
    (arm === "both" ? extra : "Try “Both” proposers for the full system.");
}
function toggleBlind() {
  const on = $("#showblind").checked;
  $("#blindline").classList.toggle("hidden", !on);
  $("#enblindline").classList.toggle("hidden", !on);
}

function select(id) {
  cur = EX.find((e) => e.id === id);
  $$(".tab").forEach((t) => t.classList.toggle("on", t.dataset.id === id));
  $("#story").textContent = cur.story;
  $("#said").innerHTML = marked(cur.H, cur.said, "diff");
  $("#hyp").innerHTML = marked(cur.said, cur.H, "diff");
  $("#dur").textContent = cur.duration.toFixed(1) + " s";
  $("#showblind").checked = false;
  arm = "both";
  renderPropose();
  loadAudio();
  step(1);
}

async function main() {
  const d = await (await fetch("data/examples.json")).json();
  EX = d.examples;
  $("#tabs").innerHTML = EX.map((e, i) => `<button class="tab" role="tab" data-id="${e.id}">Example ${i + 1}: ${esc(e.title)}</button>`).join("");
  $$(".tab").forEach((t) => t.addEventListener("click", () => select(t.dataset.id)));
  $$(".opt").forEach((b) => b.addEventListener("click", () => { arm = b.dataset.arm; renderPropose(); }));
  $$(".next[data-go]").forEach((b) => b.addEventListener("click", () => {
    const n = +b.dataset.go;
    if (n === 4) renderEdit();
    step(n);
  }));
  $("#runctc").addEventListener("click", runCTC);
  $("#showblind").addEventListener("change", toggleBlind);
  $("#again").addEventListener("click", () => { window.scrollTo({ top: 0, behavior: "smooth" }); });
  $("#play").addEventListener("click", () => {
    if (!audio) return;
    if (audio.paused) { audio.play(); $("#play").innerHTML = "&#10074;&#10074;"; tick(); }
    else { audio.pause(); $("#play").innerHTML = "&#9654;"; }
  });
  window.addEventListener("resize", () => drawWave(audio && audio.duration ? audio.currentTime / audio.duration : 0));
  select(EX[0].id);
}
main();
