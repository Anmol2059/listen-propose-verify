// Flat icons drawn as SVG (no raster or generated art), in the colours of the paper's figures.
type P = { className?: string };
export const Mic = ({ className }: P) => (
  <svg viewBox="0 0 48 48" className={className} aria-hidden><rect x="18" y="6" width="12" height="22" rx="6" fill="currentColor" />
    <path d="M12 22a12 12 0 0024 0" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    <path d="M24 34v7M17 41h14" stroke="currentColor" strokeWidth="3" strokeLinecap="round" /></svg>);
export const Bulb = ({ className }: P) => (
  <svg viewBox="0 0 48 48" className={className} aria-hidden>
    <path d="M24 6a12 12 0 00-7 21.8V33h14v-5.2A12 12 0 0024 6z" fill="none" stroke="currentColor" strokeWidth="3" strokeLinejoin="round" />
    <path d="M18 39h12M20 44h8" stroke="currentColor" strokeWidth="3" strokeLinecap="round" /></svg>);
export const Cards = ({ className }: P) => (
  <svg viewBox="0 0 48 48" className={className} aria-hidden>
    <rect x="12" y="6" width="28" height="22" rx="3" fill="none" stroke="currentColor" strokeWidth="2.5" opacity=".45" />
    <rect x="8" y="12" width="28" height="22" rx="3" fill="#fff" stroke="currentColor" strokeWidth="2.5" />
    <path d="M13 19h14M13 24h10M13 29h12" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" /></svg>);
export const Check = ({ className }: P) => (
  <svg viewBox="0 0 48 48" className={className} aria-hidden><circle cx="21" cy="21" r="13" fill="none" stroke="currentColor" strokeWidth="3.5" />
    <path d="M31 31l11 11" stroke="currentColor" strokeWidth="5" strokeLinecap="round" />
    <path d="M15 21l4.5 4.5L28 16" fill="none" stroke="currentColor" strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" /></svg>);
export const Wave = ({ className }: P) => (
  <svg viewBox="0 0 48 48" className={className} aria-hidden>
    {[6, 14, 22, 10, 28, 18, 32, 20, 12, 24, 16, 8].map((h, i) => (
      <rect key={i} x={2 + i * 3.8} y={24 - h / 2} width="2.2" height={h} rx="1.1" fill="currentColor" />))}</svg>);
export const Translate = ({ className }: P) => (
  <svg viewBox="0 0 48 48" className={className} aria-hidden>
    <rect x="4" y="7" width="24" height="18" rx="4" fill="none" stroke="currentColor" strokeWidth="3" />
    <text x="16" y="20" fontSize="10" fontWeight="700" textAnchor="middle" fill="currentColor">es</text>
    <rect x="20" y="23" width="24" height="18" rx="4" fill="currentColor" />
    <text x="32" y="36" fontSize="10" fontWeight="700" textAnchor="middle" fill="#fff">en</text></svg>);
export const Github = ({ className }: P) => (
  <svg viewBox="0 0 16 16" className={className} aria-hidden><path fill="currentColor" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" /></svg>);
export const Doc = ({ className }: P) => (
  <svg viewBox="0 0 24 24" className={className} aria-hidden><path d="M6 2h8l4 4v16H6z" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" />
    <path d="M14 2v4h4M9 12h6M9 16h6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>);
