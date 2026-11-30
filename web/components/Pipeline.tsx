"use client";
import { motion, AnimatePresence } from "framer-motion";
import { useEffect, useState } from "react";
import { Bulb, Cards, Check, Mic, Translate, Wave } from "./Icons";

// A looping, story-like teaser of the arancel example: the stage advances every ~1.8 s.
const STAGES = [
  "The speaker says “arancel” (tariff).",
  "Whisper base writes the non-word “la lanzel”.",
  "The term memory and the language model propose “arancel”.",
  "The CTC verifier finds “arancel” in exactly those frames and accepts the edit.",
  "The translator now writes “the tariff reduction”.",
];

function Box({ on, tone, icon, title, sub }: { on: boolean; tone: string; icon: React.ReactNode; title: string; sub: string }) {
  return (
    <motion.div animate={{ scale: on ? 1.04 : 1, opacity: on ? 1 : 0.55 }} transition={{ type: "spring", stiffness: 260, damping: 22 }}
      className={`card flex min-w-0 flex-1 flex-col items-center gap-1.5 border-t-4 px-3 py-4 ${tone}`}>
      <div className="h-9 w-9">{icon}</div>
      <div className="text-[15px] font-semibold text-ink">{title}</div>
      <div className="text-[12.5px] leading-snug text-muted">{sub}</div>
    </motion.div>
  );
}
const Arrow = ({ on }: { on: boolean }) => (
  <motion.div animate={{ opacity: on ? 1 : 0.3, x: on ? 2 : 0 }} className="hidden self-center text-xl text-muted md:block">→</motion.div>);

export default function Pipeline() {
  const [st, setSt] = useState(0);
  useEffect(() => { const t = setInterval(() => setSt((s) => (s + 1) % 5), 1900); return () => clearInterval(t); }, []);
  const word = st === 0 ? null : st === 1 || st === 2 ? "la lanzel" : "arancel";
  return (
    <div className="mx-auto mt-12 max-w-4xl text-left">
      <div className="flex flex-col gap-3 md:flex-row md:items-stretch">
        <Box on={st === 0} tone="border-t-rec text-rec" icon={<Mic />} title="Speech" sub="“… la bajada del arancel …”" />
        <Arrow on={st === 1} />
        <Box on={st === 1} tone="border-t-rec text-rec" icon={<Wave />} title="Listen" sub="any recognizer writes a transcript" />
        <Arrow on={st === 2} />
        <Box on={st === 2} tone="border-t-prop text-prop" icon={<div className="flex"><Cards className="h-9 w-9" /><Bulb className="h-9 w-9" /></div>}
          title="Propose" sub="term memory + language model" />
        <Arrow on={st === 3} />
        <Box on={st === 3} tone="border-t-ver text-ver" icon={<Check />} title="Verify" sub="a CTC model listens again" />
        <Arrow on={st === 4} />
        <Box on={st === 4} tone="border-t-mt text-mt" icon={<Translate />} title="Translate" sub="NLLB-200 3.3B" />
      </div>
      <div className="mt-6 grid gap-2 rounded-2xl border border-line bg-paper p-4 text-[15px] md:grid-cols-[150px_1fr]">
        <span className="text-[12px] font-semibold uppercase tracking-wider text-muted">transcript</span>
        <span>… que la bajada de{" "}
          <AnimatePresence mode="wait">
            {word && (<motion.mark key={word} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }}
              className={word === "arancel" ? "g" : "d"}>{word}</motion.mark>)}
          </AnimatePresence>{" "}iba a ser hasta los 75 euros …</span>
        <span className="text-[12px] font-semibold uppercase tracking-wider text-muted">English</span>
        <span>… that the{" "}
          <AnimatePresence mode="wait">
            <motion.mark key={st === 4 ? "t" : "l"} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className={st === 4 ? "g" : "d"}>{st === 4 ? "tariff reduction" : "decrease in the price of lanzel"}</motion.mark>
          </AnimatePresence>{" "}would be up to EUR 75 …</span>
      </div>
      <AnimatePresence mode="wait">
        <motion.p key={st} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
          className="mt-3 text-center text-[14px] text-muted">{STAGES[st]}</motion.p>
      </AnimatePresence>
    </div>
  );
}
