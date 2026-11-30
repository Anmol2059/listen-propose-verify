"""exp58 -- journal: LLM-judge validation of the exact-match loss labels.

Exact matching of a term's canonical English form counts a correct paraphrase
as a loss, which matters most for the interpreter (y_int). Each judged unit
gets one of five categories for how the Spanish term is rendered:

  A literal / inflected form        B paraphrase, meaning kept
  C vague or generic (pronoun, more general word: specific meaning lost)
  D omitted                         E mistranslated

  --part sample   stratified sample (seed 0): 200 y_int=1, 50 y_int=0,
                  100 y_st=1, 50 y_mt=1 (large-v3 labels) -> sample.jsonl
  --part gemini   judge a file with Gemini (gemini-3.8-flash)
  --part qwen     judge a file with Qwen2.5-14B-Instruct locally (GPU)
  --part full     all y_int units (lost and kept) -> full_int.jsonl, for a
                  semantic interpreter label judged by Gemini

    python experiments/exp58_journal_judge/run.py --part sample
    python experiments/exp58_journal_judge/run.py --part gemini --file sample
    CUDA_VISIBLE_DEVICES=1 python experiments/exp58_journal_judge/run.py --part qwen --file sample
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
J = REPO / "data/journal"
sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
from terms import with_terms  # noqa: E402
OUT = REPO / "experiments/exp58_journal_judge/results"
SKIP = {"SPAUSE", "PUNCT", "FPAUSE", "CONTEXT"}
WIN = (-2.0, 12.0)  # interpreter context shown to the judge (label window is [-0.5, +10])

PROMPT = """You are evaluating whether a translation conveys one Spanish term from a European Parliament speech.

Spanish source sentence: "{src}"
Term (Spanish): "{term}"   literal English: "{en}"

English segment from {who}: "{tgt}"
{note}
How is the meaning of the term rendered in the English segment?
A = with the literal English form or an inflected form of it
B = with different wording that keeps the specific meaning (synonym, paraphrase, other part of speech)
C = only vaguely or generically (a more general word, a pronoun, a summary): the specific meaning is lost
D = not rendered at all (omitted)
E = rendered with a wrong meaning

Answer with JSON only: {{"label": "A|B|C|D|E", "quote": "the exact English span, or empty"}}"""

PROMPT_ASR = """You are evaluating whether an automatic Spanish speech transcript preserves one term of a European Parliament or read-speech sentence.

Reference (what was said): "{src}"
Term: "{term}"

Automatic transcript: "{tgt}"

How is the term rendered in the automatic transcript?
A = the same word, or a form differing only in spelling, accents, capitalisation, inflection or number format
B = different wording that keeps the specific meaning
C = only vaguely or generically: the specific meaning is lost
D = missing from the transcript
E = replaced by a word with a different meaning (misrecognised)

Answer with JSON only: {{"label": "A|B|C|D|E", "quote": "the exact transcript span, or empty"}}"""

# v2 (2026-11-25): a blind check on 120 recognition losses showed the 32B judge
# calling phonetically spelled names (Valkenende for Balkenende) and inflected
# forms "wrong meaning", against the rubric. v2 states those cases explicitly;
# it was fixed before, and validated on a fresh blind sample after, re-judging.
PROMPT_ASR2 = """You are evaluating whether an automatic Spanish speech transcript preserves one term of a European Parliament or read-speech sentence.

Reference (what was said): "{src}"
Term: "{term}"

Automatic transcript: "{tgt}"

How is the term rendered in the automatic transcript?
A = the same word or name. This includes forms that differ only in spelling, accents, capitalisation, hyphenation, inflection (number, gender, tense, mood) or number format, and names or rare words written as they sound, as long as a reader would still recognise the same word or name (e.g. "Valkenende" for "Balkenende", "co-decisión" for "codecisión")
B = different wording that keeps the specific meaning
C = only vaguely or generically: the specific meaning is lost
D = missing from the transcript (also when a repetition, false start or self-correction containing the term was left out)
E = replaced by a different word, or by a spelling a reader would not recognise as the same word or name (misrecognised)

Answer with JSON only: {{"label": "A|B|C|D|E", "quote": "the exact transcript span, or empty"}}"""

WHO = {"int": ("a professional simultaneous interpreter (transcribed speech)",
               "The segment covers a few seconds around the term and may include neighbouring sentences.\n"),
       "st": ("a machine translation of an automatic transcript of the sentence", ""),
       "mt": ("a machine translation of the sentence", "")}


def build_items_xc(corpus: str) -> pd.DataFrame:
    """Cross-corpus (no interpreter): English form from the shared term_en cache."""
    import sys as _s
    _s.path.insert(0, str(REPO / "experiments/exp53_journal_labels"))
    D = J / corpus
    df = with_terms(pd.read_parquet(D / "table_large-v3.parquet"), D, "any")
    te = json.loads((J / "term_en.json").read_text())
    df["en_form"] = [te.get(t, "") for t in df.token]
    casc = {(r["session"], r["sent"]): r for r in map(json.loads, (D / "cascade_large-v3.jsonl").open())}
    for c in ("gold", "mt_gold", "mt_asr", "asr"):
        df["src" if c == "gold" else c] = [casc[(s, t)][c] for s, t in zip(df.session, df.sent)]
    return df


def part_xc(corpus: str):
    df = build_items_xc(corpus)
    n = 0
    with (OUT / f"xc_{corpus}.jsonl").open("w") as f:
        for kind in ("asr2", "st", "mt"):
            y = "y_asr" if kind == "asr2" else f"y_{kind}"
            if y not in df:
                continue
            for r in df[df[y] == 1].itertuples():
                f.write(json.dumps(item(r, kind), ensure_ascii=False) + "\n")
                n += 1
    print(corpus, "lost units to judge", n)


def part_asr():
    df = build_items()
    with (OUT / "full_asr.jsonl").open("w") as f:
        for r in df[df.y_asr == 1].itertuples():
            f.write(json.dumps(item(r, "asr"), ensure_ascii=False) + "\n")
    print("asr lost units", int((df.y_asr == 1).sum()))


def part_epic_any():
    """EPIC items for the union of all term definitions (exp60): recognition
    losses with the v2 prompt, every interpreter unit, cascade and translation
    losses. Already-judged int/st/mt keys are seeded from the earlier full run."""
    df = build_items()
    n = 0
    with (OUT / "full_any.jsonl").open("w") as f:
        for r in df[df.y_asr == 1].itertuples():
            f.write(json.dumps(item(r, "asr2"), ensure_ascii=False) + "\n")
            n += 1
        d2 = df[df.has_en == 1]
        for kind, sel in (("int", d2.y_int.notna()), ("st", d2.y_st == 1), ("mt", d2.y_mt == 1)):
            for r in d2[sel].itertuples():
                f.write(json.dumps(item(r, kind), ensure_ascii=False) + "\n")
                n += 1
    print("EPIC items (any term definition)", n)


def build_items() -> pd.DataFrame:
    df = with_terms(pd.read_parquet(J / "table_large-v3.parquet"), J, "any")
    casc = {(r["session"], r["sent"]): r for r in map(json.loads, (J / "cascade_large-v3.jsonl").open())}
    df["asr"] = [casc[(s, t)]["asr"] for s, t in zip(df.session, df.sent)]
    interp = defaultdict(list)
    for l in (J / "epic_words.jsonl").open():
        r = json.loads(l)
        if r["side"] == "interpreter" and "start" in r and r["pos"] not in SKIP and r.get("pause_s") is None:
            interp[r["session"]].append((r["start"], r["token"].rstrip("=")))
    df["src"] = [casc[(s, t)]["gold"] for s, t in zip(df.session, df.sent)]
    df["mt_gold"] = [casc[(s, t)]["mt_gold"] for s, t in zip(df.session, df.sent)]
    df["mt_asr"] = [casc[(s, t)]["mt_asr"] for s, t in zip(df.session, df.sent)]
    df["int_text"] = [" ".join(w for t, w in interp[s] if a + WIN[0] <= t <= b + WIN[1])
                      for s, a, b in zip(df.session, df.start, df.end)]
    return df


def item(r, kind: str) -> dict:
    if kind in ("asr", "asr2"):
        return {"session": r.session, "idx": r.idx if isinstance(r.idx, str) else int(r.idx), "kind": kind,
                "term": r.token, "en": "", "src": r.src, "tgt": r.asr, "y": int(r.y_asr),
                "prompt": (PROMPT_ASR2 if kind == "asr2" else PROMPT_ASR).format(src=r.src, term=r.token, tgt=r.asr)}
    tgt = {"int": getattr(r, "int_text", ""), "st": r.mt_asr, "mt": r.mt_gold}[kind]
    return {"session": r.session, "idx": r.idx if isinstance(r.idx, str) else int(r.idx), "kind": kind,
            "term": r.token, "en": r.en_form,
            "src": r.src, "tgt": tgt, "y": int(getattr(r, f"y_{kind}")),
            "prompt": PROMPT.format(src=r.src, term=r.token, en=r.en_form, who=WHO[kind][0], tgt=tgt,
                                    note=WHO[kind][1])}


def part_sample():
    df = build_items()
    out = []
    df = df[df.has_en == 1]
    for kind, y, n in (("int", 1, 200), ("int", 0, 50), ("st", 1, 100), ("mt", 1, 50)):
        d = df[df[f"y_{kind}"] == y]
        out += [item(r, kind) for r in d.sample(n, random_state=0).itertuples()]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "sample.jsonl").open("w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("sample", len(out))


def part_full():
    df = build_items()
    df = df[df.has_en == 1]
    n = 0
    with (OUT / "full_int.jsonl").open("w") as f:
        for kind, sel in (("int", df.y_int.notna()), ("st", df.y_st == 1), ("mt", df.y_mt == 1)):
            for r in df[sel].itertuples():
                f.write(json.dumps(item(r, kind), ensure_ascii=False) + "\n")
                n += 1
    print("full set (all y_int units, lost y_st / y_mt units)", n)


def parse(text: str) -> dict:
    m = re.search(r"\{.*?\}", text or "", re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    lab = str(j.get("label", "")).strip().upper()[:1]
    if lab not in "ABCDE" or not lab:
        m2 = re.search(r'"label"\s*:\s*"([A-E])', text or "")
        lab = m2.group(1) if m2 else "?"
    return {"label": lab, "quote": str(j.get("quote", ""))[:200], "raw": (text or "")[:300]}


def run_judge(name: str, fn, file: str, workers: int):
    src = OUT / f"{file}.jsonl"
    dst = OUT / f"{file}_{name}.jsonl"
    items = [json.loads(l) for l in src.open()]
    done = {(r["session"], r["idx"], r["kind"]) for r in map(json.loads, dst.open())} if dst.exists() else set()
    todo = [x for x in items if (x["session"], x["idx"], x["kind"]) not in done]
    print(f"{name}: {len(todo)} to judge ({len(done)} done)", flush=True)
    with dst.open("a") as f:
        for k, (j, res) in enumerate(fn(todo, workers)):
            x = todo[j]
            f.write(json.dumps({k2: x[k2] for k2 in ("session", "idx", "kind", "y")} | res,
                               ensure_ascii=False) + "\n")
            f.flush()
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", flush=True)


def gemini_fn(items, workers):
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types
    load_dotenv(REPO / ".env")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                          http_options=types.HttpOptions(timeout=60_000))  # ms; a hung call blocked the pool
    cfg = types.GenerateContentConfig(temperature=0.0)

    def one(x):
        for attempt in range(6):
            try:
                return parse(client.models.generate_content(model="gemini-3.8-flash", contents=x["prompt"],
                                                            config=cfg).text)
            except Exception as e:  # noqa: BLE001 -- rate limits: back off
                import time
                time.sleep(5 * (attempt + 1))
                err = str(e)[:200]
        return {"label": "?", "quote": "", "raw": "ERROR " + err}

    from concurrent.futures import as_completed
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one, x): k for k, x in enumerate(items)}
        for f in as_completed(futs):
            yield futs[f], f.result()


QWEN = {"qwen": "Qwen/Qwen2.5-14B-Instruct", "qwen32": "Qwen/Qwen2.5-32B-Instruct"}


def _safe_p2p():
    """Route GPU->GPU tensor copies through host memory. Peer-to-peer copies
    between the two RTX 6000 Ada cards on thau06/thau08 return corrupted data
    (max error ~5 on a bf16 copy), which turned a model split over both GPUs
    into random-token output."""
    import torch
    if getattr(torch.Tensor.to, "_safe", False):
        return
    orig = torch.Tensor.to

    def to(self, *args, **kwargs):
        if self.is_cuda:
            dev = torch._C._nn._parse_to(*args, **{k: v for k, v in kwargs.items() if k != "copy"})[0]
            if dev is not None and dev.type == "cuda" and (dev.index or 0) != self.device.index:
                return orig(orig(self, "cpu"), *args, **kwargs)
        return orig(self, *args, **kwargs)
    to._safe = True
    torch.Tensor.to = to


def qwen_fn(items, workers, name="qwen"):
    import torch
    if "32B" in QWEN[name]:
        _safe_p2p()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = QWEN[name]
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16,
                                                 device_map="auto" if "32B" in name else "cuda").eval()
    bs = 24
    for i in range(0, len(items), bs):
        b = items[i:i + bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False,
                                         add_generation_prompt=True) for x in b]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=80, do_sample=False)
        for k, row in enumerate(tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
            yield i + k, parse(row)


def load_j(name: str) -> dict:
    f = OUT / name
    return {(r["session"], r["idx"], r["kind"]): r for r in map(json.loads, f.open())} if f.exists() else {}


def kappa(a: list, b: list) -> float:
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b))


def part_analyze(judge: str = "qwen"):
    """Judge agreement (Gemini, Qwen, Claude subset); semantic labels from the full run of `judge`."""
    from datetime import datetime

    import numpy as np
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "full_judge": judge}
    lost = lambda L: int(L in "CDE")  # noqa: E731
    g, q = load_j("sample_gemini.jsonl"), load_j("sample_qwen.jsonl")
    c = {}
    cf = OUT / "sample_claude_int60.json"
    if cf.exists():
        cj = json.loads(cf.read_text())
        c = {(s_, i_, "int"): {"label": L} for (s_, i_), L in zip(cj["keys"], cj["labels"])}

    def agree(x: dict, y: dict) -> dict | None:
        ks = [k for k in x if k in y and x[k]["label"] != "?" and y[k]["label"] != "?"]
        if not ks:
            return None
        out = {"n": len(ks),
               "raw_5way": float(np.mean([x[k]["label"] == y[k]["label"] for k in ks])),
               "kappa_5way": kappa([x[k]["label"] for k in ks], [y[k]["label"] for k in ks]),
               "raw_binary": float(np.mean([lost(x[k]["label"]) == lost(y[k]["label"]) for k in ks])),
               "kappa_binary": kappa([lost(x[k]["label"]) for k in ks], [lost(y[k]["label"]) for k in ks])}
        for kd in ("int", "st", "mt"):
            kk = [k for k in ks if k[2] == kd]
            if len(kk) > 10:
                out[f"kappa_binary_{kd}"] = kappa([lost(x[k]["label"]) for k in kk], [lost(y[k]["label"]) for k in kk])
        return out

    rep["agreement"] = {"gemini_qwen": agree(g, q), "claude_gemini": agree(c, g), "claude_qwen": agree(c, q)}
    print("agreement", json.dumps(rep["agreement"], indent=1))
    full = {**load_j(f"full_int_{judge}.jsonl"), **load_j(f"full_int_a_{judge}.jsonl"),
            **load_j(f"full_int_b_{judge}.jsonl")}  # the full run was split over two GPUs
    df = pd.read_parquet(J / "table_large-v3.parquet")
    df = df[df.rare_term]
    rep["full"] = {}
    sem = df[["session", "idx"]].copy()
    for kd in ("int", "st", "mt"):
        y = df[f"y_{kd}"]
        labs = [full.get((s, int(i), kd), {}).get("label", "?") if v == 1 else "kept"
                for s, i, v in zip(df.session, df.idx, y)]
        ys = [np.nan if np.isnan(v) else (0 if v == 0 else (int(L in "CDE") if L in "ABCDE" else 1))
              for v, L in zip(y, labs)]
        sem[f"y_{kd}_sem"] = ys
        lost_labs = pd.Series([L for L, v in zip(labs, y) if v == 1])
        rep["full"][kd] = {"n": int(y.notna().sum()), "rate_exact": float(y.mean()),
                           "rate_semantic": float(np.nanmean(ys)),
                           "lost_breakdown": {k: int(v) for k, v in lost_labs.value_counts().items()}}
        print(kd, json.dumps(rep["full"][kd]))
    # kept-unit check (sample): judged A or B?
    kept = [r["label"] for k, r in g.items() if r["y"] == 0]
    rep["kept_check"] = {k: kept.count(k) for k in "ABCDE?"}
    sem.to_parquet(J / "sem_labels.parquet")
    f = OUT / f"judge_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1))
    print("wrote", f)


def part_labels(judge: str):
    """Semantic labels from `judge` for EPIC (int/st/mt + asr) and every judged
    cross-corpus file -> <corpus dir>/sem_labels_large-v3.parquet; plus the
    judge's agreement with Claude (60) and Gemini (400) on the sample."""
    from datetime import datetime

    import numpy as np
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "judge": judge, "corpora": {}}
    lost = lambda L: int(L in "CDE")  # noqa: E731
    jj = load_j(f"sample_{judge}.jsonl")
    g = load_j("sample_gemini.jsonl")
    c = {}
    cf = OUT / "sample_claude_int60.json"
    if cf.exists():
        cj = json.loads(cf.read_text())
        c = {(s_, i_, "int"): {"label": L} for (s_, i_), L in zip(cj["keys"], cj["labels"])}
    for nm, ref in (("gemini", g), ("claude", c)):
        ks = [k for k in jj if k in ref and jj[k]["label"] != "?" and ref[k]["label"] != "?"]
        if ks:
            rep[f"agree_{nm}"] = {"n": len(ks),
                                  "kappa_5way": kappa([jj[k]["label"] for k in ks], [ref[k]["label"] for k in ks]),
                                  "kappa_binary": kappa([lost(jj[k]["label"]) for k in ks],
                                                        [lost(ref[k]["label"]) for k in ks]),
                                  "raw_binary": float(np.mean([lost(jj[k]["label"]) == lost(ref[k]["label"])
                                                               for k in ks]))}
    print(json.dumps({k: v for k, v in rep.items() if k.startswith("agree")}, indent=1))
    todo = [("epic", J, {**load_j(f"full_int_a_{judge}.jsonl"), **load_j(f"full_int_b_{judge}.jsonl"),
                         **load_j(f"full_asr_{judge}.jsonl"), **load_j(f"full_any_{judge}.jsonl")})]
    for f in sorted(OUT.glob(f"xc_*_{judge}.jsonl")):
        cname = f.name[3:-len(f"_{judge}.jsonl")]
        todo.append((cname, J / cname, load_j(f.name)))
    # recognition (asr2) texts for the orthographic correction (orth_fix.py): an E verdict on a
    # near-identical rendering of the term is the judge's validated failure mode -> A
    # The same correction for every judged stage (st, mt, int: the output vs the term and its English
    # form), since names misspelled by the recogniser propagate into the translation.
    from orth_fix import TAU, near_match
    texts = {}
    for f in [OUT / "full_any.jsonl", OUT / "full_int_a.jsonl", OUT / "full_int_b.jsonl", *sorted(OUT.glob("xc_*.jsonl"))]:
        if not f.exists() or any(f.name.endswith(f"_{j}.jsonl") for j in (*QWEN, "gemini")):
            continue
        for l in f.open():
            r = json.loads(l)
            if r.get("kind") in ("asr2", "st", "mt", "int"):
                # English side: the English form, plus the Spanish form only for names (capitalised) -- a
                # Spanish common word close to an English one can be a false friend (informe / inform)
                forms = [r["term"]] if r["kind"] == "asr2" else (
                    ([r["en"]] if r.get("en") else []) + ([r["term"]] if r["term"][:1].isupper() else []))
                texts[(r["session"], r["idx"], r["kind"])] = (forms, r["tgt"])

    def corrected(L, forms, tgt):
        return "A" if L == "E" and any(near_match(x, tgt) for x in forms if x) else L
    rep["orth_fix"] = {"tau": TAU, "items_with_text": len(texts), "kinds": ["asr2", "st", "mt", "int"], "flipped": {}}
    for cname, d, full in todo:
        if not full:
            continue
        if not (d / "terms.parquet").exists():
            continue
        df = with_terms(pd.read_parquet(d / "table_large-v3.parquet"), d, "any")
        sem = df[["session", "idx"]].copy()
        rc = {}
        # asr2 = recognition judged with the v2 prompt (headline); asr = v1 (kept for comparison)
        for kd in ("asr2", "asr", "int", "st", "mt"):
            ycol = "y_asr" if kd == "asr2" else f"y_{kd}"
            if ycol not in df:
                continue
            y = df[ycol]
            key = lambda i: i if isinstance(i, str) else int(i)  # noqa: E731
            labs = [full.get((s_, key(i), kd), {}).get("label", "?") if v == 1 else "kept"
                    for s_, i, v in zip(df.session, df.idx, y)]
            if kd in ("asr2", "st", "mt", "int"):
                raw = [np.nan if pd.isna(v) else (0 if v == 0 else (int(L in "CDE") if L in "ABCDE" else np.nan))
                       for v, L in zip(y, labs)]
                sem[{"asr2": "y_asr_sem_raw"}.get(kd, f"y_{kd}_sem_raw")] = raw  # uncorrected judge (validation)
                new = [corrected(L, *texts.get((s_, key(i), kd), ([], ""))) if L == "E" else L
                       for L, s_, i in zip(labs, df.session, df.idx)]
                rep["orth_fix"]["flipped"][f"{cname}:{kd}"] = int(sum(a != b for a, b in zip(labs, new)))
                labs = new
            if not any(L in "ABCDE" for L in labs if L != "kept"):
                continue
            ys = [np.nan if pd.isna(v) else (0 if v == 0 else (int(L in "CDE") if L in "ABCDE" else np.nan))
                  for v, L in zip(y, labs)]
            sem[{"asr2": "y_asr_sem", "asr": "y_asr_sem_v1"}.get(kd, f"y_{kd}_sem")] = ys
            ll = pd.Series([L for L, v in zip(labs, y) if v == 1])
            rc[kd] = {"n": int(y.notna().sum()), "rate_exact": float(y.mean()), "rate_semantic": float(np.nanmean(ys)),
                      "judged": int(ll.isin(list("ABCDE")).sum()),
                      "lost_breakdown": {k: int(v) for k, v in ll.value_counts().items()}}
            print(cname, kd, json.dumps(rc[kd]))
        sem.to_parquet(d / "sem_labels_large-v3.parquet")
        rep["corpora"][cname] = rc
    f = OUT / f"labels_{judge}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1))
    print("wrote", f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["sample", "full", "asr", "xc", "epic_any", "gemini", "qwen", "analyze", "labels"])
    ap.add_argument("--model", default="qwen", choices=list(QWEN), help="local judge for --part qwen")
    ap.add_argument("--corpus", default="europarlst_full", help="for --part xc")
    ap.add_argument("--file", default="sample")
    ap.add_argument("--judge", default="qwen", help="judge whose full run gives the semantic labels")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.part == "sample":
        part_sample()
    elif a.part == "full":
        part_full()
    elif a.part == "asr":
        part_asr()
    elif a.part == "xc":
        part_xc(a.corpus)
    elif a.part == "epic_any":
        part_epic_any()
    elif a.part == "labels":
        part_labels(a.judge)
    elif a.part == "analyze":
        part_analyze(a.judge)
    elif a.part == "gemini":
        run_judge("gemini", gemini_fn, a.file, a.workers)
    else:
        run_judge(a.model, lambda it, w: qwen_fn(it, w, a.model), a.file, a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
