import sys, collections
sys.path.insert(0, "/mnt/thau08a/aguragain/TFM/experiments/exp61_bias_matrix")
from evaluate import *  # noqa
from orth_fix import near_match
SRC = {"whisper": ["asr_none", "asr_oracle"], "whisperbase": ["asr_none"], "whisperprompt": ["asr_oracle"],
       "whisperbaseprompt": ["asr_oracle"], "seamless": ["asr_none", "asr_oracle"]}
for corpus in sys.argv[1:]:
    d = corpus_dir(corpus); sents, words, doc_of = load_corpus(corpus)
    out = {}
    for s, cols in SRC.items():
        f = d / f"bias_{s}_main.jsonl"
        for k, r in resume(f).items():
            for c in cols:
                if c in r: out.setdefault(k, {})[f"{s}:{c}"] = r[c]
    n = max(len(r) for r in out.values()); ks = {k for k, r in out.items() if len(r) == n}
    df = load(corpus, "large-v3", "term_domain"); df = df[[(s, t) in ks for s, t in zip(df.session, df.sent)]]
    miss = lambda t, v: LAB.norm(t) not in set(LAB.toks(v)) and not near_match(t, v)
    lost = df[[miss(t, out[(s, n_)]["whisper:asr_none"]) for t, s, n_ in zip(df.token, df.session, df.sent)]]
    cons = lost[[all(miss(t, v) for v in out[(s, n_)].values()) for t, s, n_ in zip(lost.token, lost.session, lost.sent)]]
    rec = lost.drop(cons.index)
    addr = {"presidenta", "presidente", "señorías", "señorias", "comisario", "comisaria", "señora", "señor", "colegas", "diputados", "diputadas"}
    fa = lambda x: (x.token.str.lower().isin(addr)).mean()
    # whole-sentence failure: large-v3 hyp shares < 30% of gold tokens (segment misalignment / hallucination)
    def ov(s, n_):
        g = set(LAB.toks(CAS.gold_text(words[(s, n_)]))); h = set(LAB.toks(out[(s, n_)]["whisper:asr_none"]))
        return len(g & h) / max(1, len(g))
    fs = lambda x: (pd.Series([ov(s, n_) for s, n_ in zip(x.session, x.sent)]) < 0.3).mean()
    print(f"{corpus}: lost={len(lost)} consensus-missed={len(cons)} ({len(cons)/len(lost):.2f})")
    print(f"   consensus-missed: address formula {fa(cons):.2f}, in sentence 0 {(cons.sent==0).mean():.2f}, whole-segment mismatch {fs(cons):.2f}")
    print(f"   recoverable lost: address formula {fa(rec):.2f}, in sentence 0 {(rec.sent==0).mean():.2f}, whole-segment mismatch {fs(rec):.2f}")
    print("   top consensus-missed:", collections.Counter(cons.token.str.lower()).most_common(15))
