import { Doc, Github } from "./Icons";
import Pipeline from "./Pipeline";

const AUTHORS = ["Anmol Guragain", "Santosh Dahal", "Jaime Bellver-Soler", "Ricardo de Córdoba", "Luis Fernando D'Haro"];

export default function Hero() {
  return (
    <header className="relative overflow-hidden border-b border-line bg-white">
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(900px_360px_at_50%_-80px,#e6f2ef,transparent)]" />
      <div className="section relative pb-10 pt-16 text-center md:pt-20">
        <p className="eyebrow">Computer Speech &amp; Language · under review</p>
        <h1 className="mt-4 font-serif text-[44px] font-semibold leading-[1.05] tracking-tight md:text-[64px]">
          Listen, Propose, Verify</h1>
        <p className="mx-auto mt-4 max-w-2xl font-serif text-[20px] text-[#3a464e] md:text-[23px]">
          Recovering lost domain terms in cascaded speech translation</p>
        <p className="mt-7 text-[16px] font-medium text-ink">
          {AUTHORS.map((a, i) => (<span key={a}>{a}{i < AUTHORS.length - 1 && <span className="mx-2 text-line">|</span>}</span>))}
        </p>
        <p className="mt-1 text-[14px] text-muted">THAU · IPTC · Universidad Politécnica de Madrid</p>
        <div className="mt-7 flex flex-wrap justify-center gap-3">
          <a href="#demo" className="inline-flex items-center gap-2 rounded-full bg-ink px-5 py-2.5 text-[15px] font-semibold text-white transition hover:-translate-y-0.5 hover:bg-[#2c3a42]">
            ▶ Try the walkthrough</a>
          <a href="https://github.com/Anmol2059/listen-propose-verify" className="inline-flex items-center gap-2 rounded-full border border-ink/80 bg-white px-5 py-2.5 text-[15px] font-semibold transition hover:-translate-y-0.5">
            <Github className="h-4 w-4" /> Code</a>
          <span className="inline-flex cursor-default items-center gap-2 rounded-full border border-line bg-white px-5 py-2.5 text-[15px] font-semibold text-muted" title="The paper is under review">
            <Doc className="h-4 w-4" /> Paper · under review</span>
        </div>
        <Pipeline />
      </div>
    </header>
  );
}
