"""exp60 -- one term definition for every corpus (+ language/markup filter).

Writes data/journal/<corpus>/terms.parquet keyed by (session, idx) with
  zipf_es / zipf_en / zipf_fr : OpenSubtitles-2018 Zipf frequency (hermitdave
                                FrequencyWords, accent-folded), corpus-independent
  foreign  : annotation markup ("starts speaking))", "assistant") or a word that
             is clearly English/French rather than Spanish (non-Spanish passages
             in EPIC, quoted foreign names elsewhere stay unless markup)
  rare_main: MAIN rare-term rule, same on every corpus: content word, >=5 chars,
             zipf_es < 4 (<=10 per million), not a parliamentary formula, not foreign
  rare_doc : the earlier corpus-relative rule (<=5% of documents), not foreign
  key_corpus : the word is KEY in the domain corpus: whole corpus vs general
             spoken Spanish (OpenSubtitles-2018), Dunning log-likelihood G2
             (2x2, 1 df), Bonferroni p < 0.05 over the corpus's eligible types,
             log2 ratio >= 2 (>= 4x as frequent); gold transcript
  term_key : STATISTICAL TERM CANDIDATE = key_corpus OR rare_main (one-off
             specialised words cannot reach corpus-level significance)
  term_domain : MAIN definition = term_key AND verified as a domain term of the
             document by an LLM (verify_terms.py, Qwen2.5-32B, in context)
  term_sugd / term_tfidf / term_llm / term_fused : the three discovery methods
             of the ICASSP paper and its SUGD+LLM fusion, on the ASR transcript
             (discovery_terms.py, sugd_terms.py, llm_terms.py)

    venv/bin/python experiments/exp60_journal_terms/terms.py epic europarlst_full covost2_all
"""
from __future__ import annotations

import math
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
J = REPO / "data/journal"
F = REPO / "datasets/freq_opensubs"
STOP_TERMS = {"señor", "señora", "presidente", "comisión", "parlamento", "europeo", "europea",
              "consejo", "gracias", "muchas", "señorías", "comisario", "unión"}
MARKUP = {"starts", "stops", "speaking", "assistant", "interpreter", "laughs", "laughter", "applause",
          "noise", "pause", "unintelligible", "overlapping", "inaudible"}
ZIPF_MAX = 4.0
KEY_P, KEY_LR = 0.05, 2.0  # Bonferroni p, log2 ratio (>= 4x general Spanish)
BLOCK = 16  # CoVoST pseudo-document: 16 consecutive utterances


def doc_map(d: Path, corpus: str) -> dict:
    """document id per session: the speech (EPIC, Europarl-ST) or a block of
    BLOCK consecutive utterances (CoVoST 2, where each session is one sentence)"""
    import json
    sents = [s for s in map(json.loads, (d / "epic_sentences.jsonl").open()) if s["side"] == "speaker"]
    order = list(dict.fromkeys(s["session"] for s in sents))
    cov = corpus.startswith("covost2")
    return {sid: (f"blk{i // BLOCK}" if cov else sid) for i, sid in enumerate(order)}


def keyness(d: Path, corpus: str, ref: Counter, units: pd.DataFrame, eligible: pd.Series) -> pd.DataFrame:
    """Corpus-level keyness of every unit's word type: the whole corpus (the
    domain) vs general spoken Spanish `ref`. Dunning G2 (2x2, 1 df), log2 ratio,
    Bonferroni-adjusted p over the corpus's eligible word types."""
    import json

    import numpy as np
    from scipy.stats import chi2
    c = Counter()
    for l in (d / "epic_words.jsonl").open():
        r = json.loads(l)
        if r["side"] == "speaker" and r["token"].isalpha():
            c[norm(r["token"])] += 1
    n, nref = sum(c.values()), sum(ref.values())
    types = {norm(t) for t, e in zip(units.token, eligible) if e}
    res = {}
    for w in types:
        a, b = c[w], ref.get(w, 0)
        if a == 0:
            continue
        e1, e2 = n * (a + b) / (n + nref), nref * (a + b) / (n + nref)
        g2 = 2 * (a * np.log(a / e1) + (b * np.log(b / e2) if b else 0.0))
        lr = np.log2((a / n) / ((b + 0.5) / nref))
        p = chi2.sf(g2, 1) if a / n > b / nref else 1.0
        res[w] = (g2, lr, min(1.0, p * len(types)))
    k = [res.get(norm(t), (np.nan, np.nan, 1.0)) for t in units.token]
    return pd.DataFrame(k, columns=["key_g2", "key_lr", "key_p_bonf"], index=units.index)


def norm(w: str) -> str:
    w = unicodedata.normalize("NFKD", w.lower())
    return "".join(c for c in w if not unicodedata.combining(c))


def ref_counts(lang: str) -> Counter:
    c = Counter()
    for l in (F / f"{lang}_full.txt").open(encoding="utf-8"):
        w, n = l.rsplit(" ", 1)
        c[norm(w)] += int(n)
    return c


def zipf_table(lang: str, c: Counter | None = None):
    c = c or ref_counts(lang)
    tot = sum(c.values())
    return lambda w: math.log10((c.get(norm(w), 0) + 1) / tot * 1e9)


def main() -> int:
    ref_es = ref_counts("es")
    zes, zen, zfr = zipf_table("es", ref_es), zipf_table("en"), zipf_table("fr")
    for corpus in sys.argv[1:] or ["epic", "europarlst_full", "covost2_all"]:
        d = J if corpus == "epic" else J / corpus
        u = pd.read_parquet(d / "units.parquet")
        t = pd.DataFrame({"session": u.session, "idx": u.idx, "token": u.token})
        t["zipf_es"] = u.token.map(zes)
        t["zipf_en"] = u.token.map(zen)
        t["zipf_fr"] = u.token.map(zfr)
        # English: clearly more English than Spanish and rare in Spanish; never a token with
        # Spanish-only letters (Germán). French: a much larger gap, because many Spanish
        # subjunctive forms are also French words (destine, estime, integre)
        es_chars = u.token.str.contains("[áíóúñ]", regex=True)
        eng = (t.zipf_en >= t.zipf_es + 1.5) & (t.zipf_es < 3.0) & ~es_chars
        fra = (t.zipf_fr >= t.zipf_es + 3.0) & (t.zipf_es < 3.0) & ~es_chars
        t["foreign"] = u.token.str.lower().isin(MARKUP) | eng | fra
        base = (u.token.str.len() >= 5) & ~u.token.map(norm).isin({norm(s) for s in STOP_TERMS}) & ~t.foreign
        t["rare_main"] = base & (t.zipf_es < ZIPF_MAX)
        t["rare_doc"] = u.rare_term & ~t.foreign
        t = pd.concat([t, keyness(d, corpus, ref_es, u, base)], axis=1)
        t["key_corpus"] = base & (t.key_p_bonf < KEY_P) & (t.key_lr >= KEY_LR)
        # statistical term candidate: key in the domain corpus OR rare in general Spanish
        t["term_key"] = t.key_corpus | t.rare_main
        t.to_parquet(d / "terms.parquet")
        fl = t[t.foreign]
        print(f"{corpus}: units {len(t)} foreign {len(fl)} ({len(fl)/len(t):.3%}) rare_main {t.rare_main.sum()} "
              f"({t.rare_main.mean():.2f}) rare_doc {t.rare_doc.sum()} ({t.rare_doc.mean():.2f}) "
              f"key_corpus {t.key_corpus.sum()} ({t.key_corpus.mean():.2f}) "
              f"term_key {t.term_key.sum()} ({t.term_key.mean():.2f})", flush=True)
        print("   foreign examples:", Counter(fl.token).most_common(25))
    return 0


if __name__ == "__main__":
    sys.exit(main())


TERMDEFS = ("term_domain", "term_key", "rare_main", "rare_doc", "term_sugd", "term_tfidf", "term_llm", "term_fused")


def with_terms(df: pd.DataFrame, d: Path, termdef: str = "term_domain") -> pd.DataFrame:
    """Merge <d>/terms.parquet into a unit table and keep the units of `termdef`
    ("rare_main" | "rare_doc" | "term_sugd" | "term_llm" | "any" = union of the
    available definitions, used to decide which losses the judge must see).
    The legacy column rare_term is overwritten with the chosen definition, so
    downstream code that filters on rare_term follows it."""
    t = pd.read_parquet(d / "terms.parquet").drop(columns=["token"])
    t["idx"] = t["idx"].astype(df["idx"].dtype)
    df = df.drop(columns=[c for c in t.columns if c in df.columns and c not in ("session", "idx")])
    df = df.merge(t, on=["session", "idx"], how="left")
    have = [c for c in TERMDEFS if c in df]
    for c in have + ["foreign"]:
        df[c] = df[c].fillna(False).astype(bool)
    m = df[have].any(axis=1) if termdef == "any" else df[termdef]
    df = df[m & ~df.foreign].copy()
    df["rare_term"] = True
    return df
