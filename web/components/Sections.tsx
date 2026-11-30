"use client";
import { motion, useInView, animate } from "framer-motion";
import { useEffect, useRef, useState } from "react";

const fade = { initial: { opacity: 0, y: 18 }, whileInView: { opacity: 1, y: 0 }, viewport: { once: true, margin: "-60px" },
  transition: { duration: 0.5, ease: "easeOut" } } as const;

function Count({ to, dec = 1, suffix = "" }: { to: number; dec?: number; suffix?: string }) {
  const ref = useRef<HTMLSpanElement>(null); const inView = useInView(ref, { once: true });
  const [v, setV] = useState(0);
  useEffect(() => { if (!inView) return; const c = animate(0, to, { duration: 1.2, ease: "easeOut", onUpdate: setV }); return () => c.stop(); }, [inView, to]);
  return <span ref={ref}>{v.toFixed(dec)}{suffix}</span>;
}

export function Summary() {
  return (
    <section className="section py-20">
      <motion.div {...fade} className="grid gap-10 md:grid-cols-[1fr_1.35fr]">
        <div><p className="eyebrow">In short</p><h2 className="h2 mt-2">A recognizer misses a term. Listen again before translating.</h2></div>
        <div className="lead space-y-4">
          <p>In cascaded speech translation, a domain term that the recognizer mishears cannot be restored by the translator,
            and a glossary in the recognizer's prompt writes listed terms whether they were said or not.</p>
          <p><b>Listen–Propose–Verify</b> repairs the transcript between recognizer and translator. A term memory of earlier
            sessions and a language model propose candidates; a separate CTC acoustic model accepts an edit only if the audio
            prefers it both to the words it replaces and to deleting them. It needs no training and nothing from the recognizer
            but its transcript.</p>
          <p>To score the repair fairly, a <b>said, written and heard audit</b> separates recognition errors from words the
            reference holds but no recognizer heard.</p>
        </div>
      </motion.div>
    </section>
  );
}

const BARS = [
  { c: "EPIC", plain: 28.2, lpv: 22.7 },
  { c: "Europarl-ST", plain: 24.6, lpv: 16.9 },
  { c: "CoVoST 2", plain: 45.7, lpv: 34.6 },
];
export function Results() {
  return (
    <section className="border-y border-line bg-white py-20">
      <div className="section">
        <motion.div {...fade}><p className="eyebrow">Results</p>
          <h2 className="h2 mt-2">Fewer lost terms, almost no broken ones</h2>
          <p className="lead mt-3 max-w-3xl">Nine recognizers of three architectures on three Spanish–English corpora, with a memory
            built only from earlier sessions. Exact domain-term loss of Whisper base:</p></motion.div>
        <div className="mt-8 grid gap-4 md:grid-cols-3">
          {BARS.map((b, i) => (
            <motion.div key={b.c} {...fade} transition={{ ...fade.transition, delay: i * 0.08 }} className="card p-5">
              <div className="text-[13px] font-semibold uppercase tracking-wider text-muted">{b.c}</div>
              <div className="mt-4 space-y-3">
                {[["plain", b.plain, "bg-[#c9d3db]"], ["with LPV", b.lpv, "bg-ver"]].map(([k, v, cls]) => (
                  <div key={k as string}>
                    <div className="flex justify-between text-[13.5px]"><span className="text-muted">{k}</span><b className="font-mono">{(v as number).toFixed(1)}%</b></div>
                    <div className="mt-1 h-2.5 overflow-hidden rounded-full bg-[#eef1f3]">
                      <motion.div initial={{ width: 0 }} whileInView={{ width: `${((v as number) / 50) * 100}%` }} viewport={{ once: true }}
                        transition={{ duration: 0.9, ease: "easeOut", delay: 0.2 }} className={`h-full rounded-full ${cls}`} /></div>
                  </div>))}
              </div>
            </motion.div>))}
        </div>
        <div className="mt-4 grid gap-4 sm:grid-cols-2 md:grid-cols-4">
          {[[<Count key="a" to={0.8} suffix="%" />, "at most, of the correct terms an edit breaks, with a memory of earlier sessions"],
            [<span key="b"><Count to={24} dec={0} /> / 27</span>, "gains that survive a speaker-cluster bootstrap with Holm correction"],
            [<span key="c">1–9%</span>, "of correct terms broken by the same language-model corrections without the check"],
            [<span key="d"><Count to={1.5} /> GB</span>, "Whisper base plus verifier, against 7.0 GB for Whisper large-v3"]].map(([n, t], i) => (
            <motion.div key={i} {...fade} transition={{ ...fade.transition, delay: i * 0.06 }} className="card p-5">
              <div className="font-serif text-[32px] font-semibold text-ver">{n}</div>
              <div className="mt-1 text-[14px] leading-snug text-muted">{t}</div>
            </motion.div>))}
        </div>
      </div>
    </section>
  );
}

export function Method() {
  return (
    <section className="section py-20">
      <motion.div {...fade}><p className="eyebrow">How the check works</p>
        <h2 className="h2 mt-2">Three questions to the audio</h2>
        <p className="lead mt-3 max-w-3xl">The verifier (wav2vec 2.0, XLSR-53 fine-tuned for Spanish) is separate from the recognizer.
          Its frame posteriors give the likelihood of any sentence: the transcript <i>H</i>, the edited transcript <i>H′</i>, and{" "}
          <i>H⁻</i> with the replaced words deleted.</p></motion.div>
      <div className="mt-8 grid gap-4 md:grid-cols-3">
        {[["Spot", "Is the term in the audio at all, and where?", "s(c) > c_min", "the best span of frames that reads the term, framed by word separators"],
          ["Fit", "Does the edited sentence fit the audio better?", "Δ = log P(H′|x) − log P(H|x) > δ", "the whole sentence is scored, not only the spotted frames"],
          ["Explain", "Does the term itself explain the frames?", "Δdel = log P(H′|x) − log P(H⁻|x) > 0", "if the recognizer wrote words never said, deleting them already helps; the term has to do better"]].map(([t, q, eq, n], i) => (
          <motion.div key={t} {...fade} transition={{ ...fade.transition, delay: i * 0.08 }} className="card p-6">
            <div className="flex items-center gap-3"><span className="grid h-8 w-8 place-items-center rounded-full bg-ver text-[14px] font-bold text-white">{i + 1}</span>
              <span className="font-serif text-[21px]">{t}</span></div>
            <p className="mt-3 text-[15.5px] font-medium">{q}</p>
            <p className="mt-3 rounded-lg bg-[#f3f6f6] px-3 py-2 font-mono text-[13px] text-[#1f4f48]">{eq}</p>
            <p className="mt-3 text-[14px] leading-relaxed text-muted">{n}</p>
          </motion.div>))}
      </div>
      <p className="mt-6 text-[14.5px] text-muted">The two thresholds are set once per recognizer on 20 calibration speeches and
        never re-tuned. Accepted edits are applied best first, without overlaps.</p>
    </section>
  );
}

const AUD = [{ c: "EPIC", v: 0.26, n: "verbatim transcripts" }, { c: "Europarl-ST", v: 0.53, n: "edited official record" },
  { c: "CoVoST 2", v: 0.09, n: "read prompts" }];
export function Audit() {
  return (
    <section className="border-y border-line bg-white py-20">
      <div className="section grid gap-10 md:grid-cols-[1fr_1.2fr]">
        <motion.div {...fade}><p className="eyebrow">Said, written and heard</p>
          <h2 className="h2 mt-2">Not every lost term was said</h2>
          <p className="lead mt-3">A panel of seven witness recognizers and a blind listening check separate recognition errors from
            words the reference holds but no recognizer heard. In Europarl-ST's edited record, about half of the term losses of
            Whisper large-v3 that are not spelling variants were never said as written. A repair should be judged on what was said.</p></motion.div>
        <motion.div {...fade} className="card self-center p-6">
          <div className="text-[13px] font-semibold uppercase tracking-wider text-muted">share of the spelling-tolerant loss no witness heard</div>
          <div className="mt-5 space-y-5">
            {AUD.map((a, i) => (
              <div key={a.c}>
                <div className="flex justify-between text-[14.5px]"><span><b>{a.c}</b> <span className="text-muted">· {a.n}</span></span>
                  <b className="font-mono">{a.v.toFixed(2)}</b></div>
                <div className="mt-1.5 h-3 overflow-hidden rounded-full bg-[#eef1f3]">
                  <motion.div initial={{ width: 0 }} whileInView={{ width: `${a.v * 100 / 0.6}%` }} viewport={{ once: true }}
                    transition={{ duration: 0.9, delay: 0.15 + i * 0.1, ease: "easeOut" }}
                    className={`h-full rounded-full ${a.v > 0.4 ? "bg-prop" : "bg-rec"}`} /></div>
              </div>))}
          </div>
        </motion.div>
      </div>
    </section>
  );
}

const BIB = `@article{guragain2026lpv,
  title   = {Listen, Propose, Verify: Recovering Lost Domain Terms in Cascaded Speech Translation},
  author  = {Guragain, Anmol and Dahal, Santosh and Bellver-Soler, Jaime and de C{\\'o}rdoba, Ricardo and D'Haro, Luis Fernando},
  journal = {Computer Speech \\& Language},
  note    = {Under review},
  year    = {2026}
}`;
export function Cite() {
  const [ok, setOk] = useState(false);
  return (
    <section className="section py-20">
      <p className="eyebrow">Citation</p><h2 className="h2 mt-2">BibTeX</h2>
      <div className="relative mt-6">
        <pre className="overflow-x-auto rounded-2xl bg-ink p-6 font-mono text-[13px] leading-relaxed text-[#e8eef1]">{BIB}</pre>
        <button onClick={() => { navigator.clipboard?.writeText(BIB); setOk(true); setTimeout(() => setOk(false), 1500); }}
          className="absolute right-4 top-4 rounded-full bg-white/10 px-3 py-1 text-[12.5px] font-semibold text-white transition hover:bg-white/20">
          {ok ? "copied" : "copy"}</button>
      </div>
    </section>
  );
}

export function Footer() {
  return (
    <footer className="border-t border-line bg-white">
      <div className="section py-8 text-[13.5px] leading-relaxed text-muted">
        Audio and the official record: Europarl-ST v1.1 (Iranzo-Sánchez et al., ICASSP 2020), European Parliament speech,
        CC BY-NC 4.0. Transcripts, candidates, frame spans and scores are those of the run reported in the paper.
        Code: <a className="underline" href="https://github.com/Anmol2059/listen-propose-verify">github.com/Anmol2059/listen-propose-verify</a>.
      </div>
    </footer>
  );
}
