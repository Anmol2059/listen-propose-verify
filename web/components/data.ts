import raw from "@/data/examples.json";

export type Cand = {
  term: string; from: string[]; direct_substitution: boolean; replaces: string; span: [number, number];
  s: number | null; delta: number; ddel: number; frames: [number, number] | null;
  accepted: boolean; applied: boolean; why_rejected: string[];
};
export type Arm = "memory" | "llm" | "both";
export type Example = {
  id: string; title: string; story: string; duration: number; audio: string; said: string; listener: string; H: string;
  memory_size: number; llm_suggestions: { wrong: string; correct: string }[];
  arms: Record<Arm, [number, number]>; candidates: Cand[];
  repaired: Record<Arm | "unverified_llm", string>; english: Record<Arm | "plain" | "unverified_llm", string>;
};
export const EXAMPLES = (raw as unknown as { examples: Example[] }).examples;
export const BASE = process.env.NEXT_PUBLIC_BASE_PATH || "";

const norm = (w: string) => w.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[^a-z0-9ñ]/g, "");
/** word-level LCS: tokens of b, flagged when not matched in a */
export function diff(a: string, b: string): [string, boolean][] {
  const A = a.split(/\s+/).filter(Boolean), B = b.split(/\s+/).filter(Boolean);
  const n = A.length, m = B.length;
  const L = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    L[i][j] = norm(A[i]) === norm(B[j]) && norm(B[j]) ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out: [string, boolean][] = []; let i = 0, j = 0;
  while (j < m) {
    if (i < n && norm(A[i]) === norm(B[j]) && norm(B[j])) { out.push([B[j], false]); i++; j++; }
    else if (i < n && L[i + 1][j] >= L[i][j + 1]) i++;
    else { out.push([B[j], !!norm(B[j])]); j++; }
  }
  return out;
}
export function decide(c: Cand, ex: Example, arm: Arm) {
  const [dl, cm] = ex.arms[arm];
  const spot = c.s === null ? null : c.s > cm;
  const fit = c.delta > dl, expl = c.ddel > 0;
  return { spot, fit, expl, ok: (spot === null || spot) && fit && expl, dl, cm };
}
export const inArm = (c: Cand, arm: Arm) =>
  arm === "both" ? true : c.from.includes(arm === "memory" ? "memory" : "language model");
