"use client";
import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useMemo, useRef, useState } from "react";
import { Arm, BASE, Cand, decide, diff, EXAMPLES, Example, inArm } from "./data";
import { Bulb, Cards, Check, Translate, Wave } from "./Icons";

const STEPS = [
  { k: "Listen", tone: "rec", icon: Wave },
  { k: "Propose", tone: "prop", icon: Bulb },
  { k: "Verify", tone: "ver", icon: Check },
  { k: "Edit", tone: "ver", icon: Cards },
  { k: "Translate", tone: "mt", icon: Translate },
] as const;
const TONE: Record<string, string> = {
  rec: "bg-rec text-white", prop: "bg-prop text-white", ver: "bg-ver text-white", mt: "bg-mt text-white",
};
const VERDICT: Record<string, string> = {
  arancel: "The term reaches the audience: the English now says “the tariff reduction”.",
  marruecos: "The audio settles it: the memory's Marruecos fits the frames and is written; the language model's guess arroces (rice) does not and is rejected. Without the check, the English would read “trade relations like rice”.",
  pepinos: "Leaving the sentence alone is the right outcome: without the check, the language model would have turned the cucumbers into peppers.",
};

function Marked({ a, b, cls }: { a: string; b: string; cls: string }) {
  return <>{diff(a, b).map(([w, c], i) => (<span key={i}>{c ? <mark className={cls}>{w}</mark> : w}{" "}</span>))}</>;
}
function Row({ label, tone, children }: { label: string; tone?: string; children: React.ReactNode }) {
  return (
    <div className="grid gap-1 md:grid-cols-[150px_1fr] md:gap-4">
      <span className={`pt-0.5 text-[11.5px] font-semibold uppercase tracking-wider ${tone ?? "text-muted"}`}>{label}</span>
      <p className="text-[16.5px] leading-relaxed">{children}</p>
    </div>
  );
}

function Player({ ex }: { ex: Example }) {
  const cv = useRef<HTMLCanvasElement>(null);
  const au = useRef<HTMLAudioElement | null>(null);
  const [peaks, setPeaks] = useState<number[] | null>(null);
  const [playing, setPlaying] = useState(false);
  const [t, setT] = useState(0);
  useEffect(() => {
    let alive = true;
    const a = new Audio(`${BASE}/${ex.audio}`);
    au.current = a; setPlaying(false); setT(0); setPeaks(null);
    a.ontimeupdate = () => setT(a.currentTime / (a.duration || 1));
    a.onended = () => { setPlaying(false); setT(0); };
    (async () => {
      try {
        const buf = await (await fetch(`${BASE}/${ex.audio}`)).arrayBuffer();
        const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        const ctx = new Ctx(); const dec = await ctx.decodeAudioData(buf); const ch = dec.getChannelData(0);
        const N = 180, step = Math.floor(ch.length / N);
        const p = Array.from({ length: N }, (_, i) => { let m = 0; for (let k = i * step; k < (i + 1) * step; k++) m = Math.max(m, Math.abs(ch[k])); return m; });
        const top = Math.max(...p) || 1; if (alive) setPeaks(p.map((x) => x / top)); ctx.close();
      } catch { /* keep the placeholder waveform */ }
    })();
    return () => { alive = false; a.pause(); };
  }, [ex]);
  useEffect(() => {
    const c = cv.current; if (!c) return;
    const dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
    c.width = w * dpr; c.height = h * dpr; const g = c.getContext("2d")!; g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    const P = peaks ?? Array.from({ length: 180 }, (_, i) => 0.25 + 0.2 * Math.abs(Math.sin(i / 4)));
    const bw = w / P.length;
    P.forEach((p, i) => { g.fillStyle = i / P.length <= t ? "#2f5e9e" : "#b9cbe3"; const bh = Math.max(2, p * (h - 6));
      g.beginPath(); g.roundRect(i * bw + 0.8, (h - bh) / 2, Math.max(1, bw - 1.6), bh, 1.5); g.fill(); });
  }, [peaks, t]);
  const toggle = () => { const a = au.current; if (!a) return; if (a.paused) { a.play(); setPlaying(true); } else { a.pause(); setPlaying(false); } };
  return (
    <div className="flex items-center gap-4 rounded-xl bg-rec-soft px-4 py-3">
      <button onClick={toggle} aria-label={playing ? "Pause" : "Play"}
        className="grid h-11 w-11 shrink-0 place-items-center rounded-full bg-rec text-white shadow transition hover:scale-105">
        {playing ? "❚❚" : "▶"}</button>
      <canvas ref={cv} className="h-16 w-full" aria-label="waveform" />
      <span className="shrink-0 font-mono text-[13px] text-muted">{ex.duration.toFixed(1)} s</span>
    </div>
  );
}

function Pill({ v, val }: { v: boolean | null; val: string }) {
  const c = v === null ? "bg-[#eef1f3] text-muted" : v ? "bg-ver-soft text-ver" : "bg-bad-soft text-bad";
  return <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-mono text-[12.5px] ${c}`}>
    {v === null ? "n/a" : v ? "✓" : "✗"} {val}</span>;
}
const f = (x: number | null) => (x === null ? "" : (x > 0 ? "+" : "") + x.toFixed(1));

export default function Walkthrough() {
  const [id, setId] = useState(EXAMPLES[0].id);
  const ex = EXAMPLES.find((e) => e.id === id)!;
  const [step, setStep] = useState(0);
  const [reach, setReach] = useState(0);
  const [arm, setArm] = useState<Arm>("both");
  const [ran, setRan] = useState<"no" | "run" | "done">("no");
  const [blind, setBlind] = useState(false);
  useEffect(() => { setStep(0); setReach(0); setArm("both"); setRan("no"); setBlind(false); }, [id]);
  useEffect(() => { setRan("no"); }, [arm]);
  const cands = useMemo(() => ex.candidates.filter((c) => inArm(c, arm)), [ex, arm]);
  const applied = useMemo(() => {
    const taken: [number, number][] = []; const s = new Set<Cand>();
    cands.filter((c) => decide(c, ex, arm).ok).sort((a, b) => b.delta - a.delta).forEach((c) => {
      const [a, b] = c.span; if (!taken.some(([x, y]) => a < y && x < b)) { taken.push([a, b]); s.add(c); }
    });
    return s;
  }, [cands, ex, arm]);
  const go = (n: number) => { setStep(n); setReach((r) => Math.max(r, n)); };
  const run = () => { setRan("run"); setTimeout(() => setRan("done"), 1500); };
  const nAcc = cands.filter((c) => decide(c, ex, arm).ok).length;
  const after = ex.repaired[arm], en = ex.english[arm];
  const [dl, cm] = ex.arms[arm];

  return (
    <section id="demo" className="section py-20">
      <p className="eyebrow">Interactive walkthrough</p>
      <h2 className="h2 mt-2">Step through three real sentences</h2>
      <p className="lead mt-3 max-w-3xl">Europarl-ST audio, Whisper base as the listener, and the transcripts, candidates and
        scores of the run reported in the paper. Pick an example and follow it from the audio to the English output.</p>

      <div className="mt-8 grid gap-3 md:grid-cols-3">
        {EXAMPLES.map((e, i) => (
          <button key={e.id} onClick={() => setId(e.id)}
            className={`card p-4 text-left transition hover:-translate-y-0.5 ${e.id === id ? "ring-2 ring-ink" : ""}`}>
            <div className="text-[12px] font-semibold uppercase tracking-wider text-muted">Example {i + 1}</div>
            <div className="mt-1 font-serif text-[18px] leading-snug">{e.title}</div>
          </button>))}
      </div>
      <p className="mt-4 text-[15.5px] text-[#3a464e]">{ex.story}</p>

      <div className="card mt-6 overflow-hidden">
        <nav className="flex overflow-x-auto border-b border-line bg-[#fafbfb]">
          {STEPS.map((s, i) => {
            const Ic = s.icon; const ok = i <= reach;
            return (
              <button key={s.k} disabled={!ok} onClick={() => go(i)}
                className={`relative flex flex-1 items-center justify-center gap-2 whitespace-nowrap px-4 py-3.5 text-[14px] font-semibold transition
                  ${i === step ? "text-ink" : ok ? "text-muted hover:text-ink" : "cursor-not-allowed text-[#b6bec4]"}`}>
                <span className={`grid h-6 w-6 place-items-center rounded-full text-[12px] ${i <= reach ? TONE[s.tone] : "bg-[#e9edf0] text-muted"}`}>{i + 1}</span>
                <Ic className="hidden h-5 w-5 sm:block" />{s.k}
                {i === step && <motion.span layoutId="bar" className="absolute inset-x-3 bottom-0 h-[3px] rounded-full bg-ink" />}
              </button>);
          })}
        </nav>

        <div className="p-6 md:p-8">
          <AnimatePresence mode="wait">
            <motion.div key={`${id}-${step}`} initial={{ opacity: 0, x: 24 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -24 }}
              transition={{ duration: 0.28, ease: "easeOut" }}>
              {step === 0 && (<div className="space-y-5">
                <h3 className="font-serif text-[22px]">The recognizer transcribes the speech</h3>
                <Player ex={ex} />
                <div className="space-y-3">
                  <Row label="Official record"><Marked a={ex.H} b={ex.said} cls="d" /></Row>
                  <Row label="Whisper base wrote" tone="text-rec"><Marked a={ex.said} b={ex.H} cls="d" /></Row>
                </div>
                <p className="text-[14px] text-muted">Words that differ from the record are marked. LPV treats the recognizer as a
                  black box and reads only this transcript.</p>
              </div>)}

              {step === 1 && (<div className="space-y-5">
                <h3 className="font-serif text-[22px]">Two proposers suggest what the term may be</h3>
                <div className="inline-flex rounded-full border border-line bg-[#f4f6f7] p-1">
                  {(["memory", "llm", "both"] as Arm[]).map((a) => (
                    <button key={a} onClick={() => setArm(a)}
                      className={`relative rounded-full px-4 py-1.5 text-[14px] font-semibold ${arm === a ? "text-white" : "text-muted"}`}>
                      {arm === a && <motion.span layoutId="seg" className="absolute inset-0 rounded-full bg-prop" />}
                      <span className="relative">{a === "memory" ? "Term memory" : a === "llm" ? "Language model" : "Both"}</span>
                    </button>))}
                </div>
                <div className="grid gap-3 md:grid-cols-2">
                  <motion.div animate={{ opacity: arm === "llm" ? 0.35 : 1 }} className="rounded-xl bg-prop-soft p-4">
                    <div className="flex items-center gap-2 font-semibold text-prop"><Cards className="h-6 w-6" /> Term memory</div>
                    <p className="mt-2 text-[14.5px] text-[#55453b]">{ex.memory_size.toLocaleString()} key words and labelled terms from
                      the records of other sitting days. The verifier spots every entry and keeps the 8 the audio reads best.</p>
                  </motion.div>
                  <motion.div animate={{ opacity: arm === "memory" ? 0.35 : 1 }} className="rounded-xl bg-prop-soft p-4">
                    <div className="flex items-center gap-2 font-semibold text-prop"><Bulb className="h-6 w-6" /> Language model</div>
                    <ul className="mt-2 space-y-1 text-[14.5px] text-[#55453b]">
                      {ex.llm_suggestions.map((s) => (<li key={s.wrong}><s className="opacity-60">{s.wrong}</s> → <b>{s.correct}</b></li>))}
                    </ul>
                  </motion.div>
                </div>
                <div>
                  <div className="text-[12px] font-semibold uppercase tracking-wider text-muted">Candidates sent to the verifier</div>
                  <div className="mt-2 flex flex-wrap gap-2">
                    <AnimatePresence>
                      {cands.map((c, i) => (
                        <motion.span key={`${arm}-${c.term}`} initial={{ opacity: 0, x: -30, scale: 0.9 }} animate={{ opacity: 1, x: 0, scale: 1 }}
                          transition={{ delay: i * 0.08, type: "spring", stiffness: 300, damping: 24 }}
                          className={`rounded-full border border-prop bg-white px-3 py-1 text-[14px] font-semibold text-prop ${c.from.includes("memory") ? "" : "border-dashed"}`}
                          title={`from the ${c.from.join(" and the ")}`}>{c.term}</motion.span>))}
                    </AnimatePresence>
                  </div>
                </div>
              </div>)}

              {step === 2 && (<div className="space-y-5">
                <h3 className="font-serif text-[22px]">The CTC model listens to the same audio again</h3>
                <div className="grid gap-3 md:grid-cols-3">
                  {[["Spot", `do some frames read the term? s > ${cm}`], ["Fit", `does the edit fit the audio better than the original? Δ > ${dl}`],
                    ["Explain", "does the term beat deleting the words? Δdel > 0"]].map(([a, b]) => (
                    <div key={a} className="rounded-xl bg-ver-soft p-3.5"><div className="font-semibold text-ver">{a}</div>
                      <div className="text-[14px] text-[#2d4b46]">{b}</div></div>))}
                </div>
                {ran === "no" && (<button onClick={run} className="rounded-full bg-ver px-5 py-2.5 font-semibold text-white shadow transition hover:-translate-y-0.5">
                  Run the acoustic check</button>)}
                {ran === "run" && (<div>
                  <div className="text-[14px] text-ver">Listening again: spotting the candidates in the frame posteriors…</div>
                  <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-ver-soft">
                    <motion.div initial={{ width: "0%" }} animate={{ width: "100%" }} transition={{ duration: 1.45, ease: "easeInOut" }} className="h-full bg-ver" />
                  </div>
                </div>)}
                {ran === "done" && (<div className="overflow-x-auto">
                  <table className="w-full min-w-[640px] text-[14.5px]">
                    <thead><tr className="border-b border-line text-left text-[11.5px] uppercase tracking-wider text-muted">
                      <th className="py-2 pr-3">candidate</th><th className="pr-3">replaces</th><th className="pr-3">spot s</th>
                      <th className="pr-3">fit Δ</th><th className="pr-3">explain Δdel</th><th>decision</th></tr></thead>
                    <tbody>
                      {cands.map((c, i) => {
                        const d = decide(c, ex, arm);
                        const why = [d.spot === false && `audio does not read it (s ≤ ${d.cm})`, !d.fit && "fits worse than the original",
                          !d.expl && "does not beat deletion"].filter(Boolean).join("; ");
                        return (
                          <motion.tr key={c.term} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.18 }}
                            className="border-b border-[#eef1f3] align-top">
                            <td className="py-2.5 pr-3"><b>{c.term}</b><div className="text-[12px] text-muted">{c.from.join(" + ")}{c.direct_substitution ? " · direct" : ""}</div></td>
                            <td className="pr-3 pt-2.5 text-muted">{c.replaces}</td>
                            <td className="pr-3 pt-2.5"><Pill v={d.spot} val={c.s === null ? "" : c.s.toFixed(1)} /></td>
                            <td className="pr-3 pt-2.5"><Pill v={d.fit} val={f(c.delta)} /></td>
                            <td className="pr-3 pt-2.5"><Pill v={d.expl} val={f(c.ddel)} /></td>
                            <td className="pt-2.5"><span className={`font-semibold ${d.ok ? "text-ver" : "text-bad"}`}>
                              {d.ok ? (applied.has(c) ? "accepted" : "accepted · overlaps a better edit") : "rejected"}</span>
                              {why && <div className="text-[12.5px] text-muted">{why}</div>}</td>
                          </motion.tr>);
                      })}
                    </tbody>
                  </table>
                  <p className="mt-3 text-[14px] text-muted">{nAcc} of {cands.length} candidates pass all three checks.
                    {nAcc ? " The accepted edit is written into the transcript." : " No edit passes, so the transcript stays as it was."}</p>
                </div>)}
              </div>)}

              {step === 3 && (<div className="space-y-4">
                <h3 className="font-serif text-[22px]">The repaired transcript</h3>
                <Row label="Before" tone="text-rec"><Marked a={after} b={ex.H} cls="d" /></Row>
                <Row label="After LPV" tone="text-ver"><Marked a={ex.H} b={after} cls="g" /></Row>
                <label className="flex cursor-pointer items-center gap-2 pt-1 text-[14.5px] text-[#3a464e]">
                  <input type="checkbox" checked={blind} onChange={(e) => setBlind(e.target.checked)} className="h-4 w-4 accent-bad" />
                  Compare with the language model's corrections applied without the check</label>
                <AnimatePresence>{blind && (<motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }}>
                  <Row label="Unverified LLM" tone="text-bad"><Marked a={ex.H} b={ex.repaired.unverified_llm} cls={ex.repaired.unverified_llm === after ? "g" : "b"} /></Row>
                </motion.div>)}</AnimatePresence>
              </div>)}

              {step === 4 && (<div className="space-y-4">
                <h3 className="font-serif text-[22px]">What the audience reads (NLLB-200 3.3B)</h3>
                <Row label="Before" tone="text-rec"><Marked a={en} b={ex.english.plain} cls="d" /></Row>
                <Row label="After LPV" tone="text-ver"><Marked a={ex.english.plain} b={en} cls="g" /></Row>
                {blind && <Row label="Unverified LLM" tone="text-bad"><Marked a={ex.english.plain} b={ex.english.unverified_llm} cls={ex.english.unverified_llm === en ? "g" : "b"} /></Row>}
                <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }}
                  className="rounded-xl bg-mt-soft p-4 text-[15.5px] text-[#3f2a63]">
                  {after !== ex.H ? "LPV repaired the transcript. " : "No edit passed the acoustic check, so the transcript is unchanged. "}
                  {arm === "both" ? VERDICT[ex.id] : "Choose both proposers in step 2 for the full system."}
                </motion.div>
              </div>)}
            </motion.div>
          </AnimatePresence>

          <div className="mt-8 flex items-center justify-between border-t border-line pt-5">
            <button onClick={() => go(Math.max(0, step - 1))} disabled={step === 0}
              className="rounded-full px-4 py-2 text-[14px] font-semibold text-muted transition enabled:hover:text-ink disabled:opacity-30">← Back</button>
            {step < 4 ? (
              <button onClick={() => go(step + 1)} disabled={step === 2 && ran !== "done"}
                className="rounded-full bg-ink px-5 py-2.5 text-[14.5px] font-semibold text-white transition enabled:hover:-translate-y-0.5 disabled:opacity-30">
                {["Propose candidates", "Listen again", "Apply the edits", "Translate"][step]} →</button>
            ) : (
              <button onClick={() => { const i = EXAMPLES.findIndex((e) => e.id === id); setId(EXAMPLES[(i + 1) % EXAMPLES.length].id); }}
                className="rounded-full bg-ink px-5 py-2.5 text-[14.5px] font-semibold text-white transition hover:-translate-y-0.5">Next example →</button>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
