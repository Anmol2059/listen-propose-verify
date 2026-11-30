"""exp63 analyses on the finished LPV outputs (no GPU).

A. Does LPV respect what was SAID?
   - edit precision: tokens LPV adds to the listener's transcript that occur in the reference sentence
   - unheard units (exp62 audit: the reference holds a word no system heard): how often each system writes them
     (LPV should not; prompt biasing does)
B. Who is rescued? Units the listener lost (exact) under its plain output; outcome = rescued by LPV mem+LLM.
   Logistic regression per corpus over the stacked listeners (listener fixed effect), standard errors clustered by
   speaker, Holm over the delivery / speaker / lexical covariates.
C. Speaker disparities before and after LPV: term loss by delivery group (EPIC: read-out / mixed / impromptu, sex;
   all corpora: speech-rate tercile of the speaker), with speaker-cluster bootstrap CIs of the gap and its change.
D. Speaker heterogeneity of the gain: between-speaker variance of the per-speaker loss reduction vs a permutation
   null (speaker labels shuffled over units within corpus and listener).

    venv/bin/python experiments/exp63_lpv/analysis.py
Writes results/analysis_<ts>.json and .md.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lpv_core import LAB, corpus_dir, load_corpus, resume  # noqa: E402
from common import CAS, select_docs  # noqa: E402

C3 = ["epic", "europarlst_full", "covost2_all"]
LS = ["tiny", "base", "small", "ctc300", "medium", "mms", "granite", "large", "seamless"]
ARMS = ["mem", "llm", "memllm", "oracle", "llmblind", "spot3", "nover"]
AUDIT = HERE.parent / "exp62_reference_audit/results"
PROMPT = {"base": ("bias_whisperbaseprompt_main", "asr_oracle"), "small": ("bias_whispersmallprompt_night", "asr_oracle")}
RNG = np.random.default_rng(2026)


def holm(p: dict) -> dict:
    ks = sorted(p, key=p.get)
    out, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * p[k]))
        out[k] = run
    return out


def units(corpus: str) -> tuple[pd.DataFrame, dict, list]:
    d = corpus_dir(corpus)
    sents, words, doc_of = load_corpus(corpus)
    keep = select_docs(sents, doc_of, "eval")
    keys = {k for k in resume(d / "bias_whisperbase_main.jsonl") if doc_of.get(k[0]) in keep}
    au = pd.read_parquet(AUDIT / f"audit_{corpus}.parquet")
    au = au[au.term_domain.astype(bool).values & np.array([(s, n) in keys for s, n in zip(au.session, au.sent)])].copy()
    return au.reset_index(drop=True), words, sorted(keys)


def lost(df: pd.DataFrame, h: dict) -> np.ndarray:
    return np.array([float(LAB.norm(t) not in set(LAB.toks(h[(s, n)]))) for t, s, n in zip(df.token, df.session, df.sent)])


def part_a(corpus, df, words, keys, out):
    d = corpus_dir(corpus)
    unheard = df.category.isin(["unheard_local", "unheard_seg"]).values
    gold = {k: Counter(LAB.toks(CAS.gold_text(words[k]))) for k in keys}
    rows = []
    for L in LS:
        r = resume(d / f"bias_lpv{L}_lpv.jsonl")
        if not r:
            continue
        none = {k: r[k]["asr_none"] for k in keys}
        y0 = lost(df, none)
        for arm in ARMS:
            h = {k: r[k][f"asr_{arm}"] for k in keys}
            add = ok = 0
            for k in keys:
                new = Counter(LAB.toks(h[k])) - Counter(LAB.toks(none[k]))
                add += sum(new.values())
                ok += sum(min(c, gold[k][w]) for w, c in new.items())
            y = lost(df, h)
            rows.append({"listener": L, "system": f"LPV {arm}", "added_tokens": add,
                         "edit_precision": ok / add if add else float("nan"),
                         "unheard_written": float(1 - y[unheard].mean()) if unheard.any() else float("nan"),
                         "unheard_written_plain": float(1 - y0[unheard].mean()) if unheard.any() else float("nan")})
        if L in PROMPT:
            stem, c = PROMPT[L]
            p = resume(d / f"{stem}.jsonl")
            if p and set(keys) <= set(p):
                h = {k: p[k][c] for k in keys}
                add = ok = 0
                for k in keys:
                    new = Counter(LAB.toks(h[k])) - Counter(LAB.toks(none[k]))
                    add += sum(new.values())
                    ok += sum(min(cc, gold[k][w]) for w, cc in new.items())
                y = lost(df, h)
                rows.append({"listener": L, "system": "prompt oracle", "added_tokens": add,
                             "edit_precision": ok / add if add else float("nan"),
                             "unheard_written": float(1 - y[unheard].mean()) if unheard.any() else float("nan"),
                             "unheard_written_plain": float(1 - y0[unheard].mean()) if unheard.any() else float("nan")})
    out["A"][corpus] = {"n_unheard": int(unheard.sum()), "rows": rows}


def speaker_rate(df):
    """speaker's median local speech rate (words / s) -> tercile label within corpus"""
    r = df.groupby("speaker_id").local_rate_wps.median()
    q = r.quantile([1 / 3, 2 / 3]).values
    lab = r.map(lambda x: "slow" if x <= q[0] else ("fast" if x > q[1] else "mid"))
    return df.speaker_id.map(lab)


def cluster_boot(df, y0, y1, grp, a, b, B=2000):
    """gap = loss(a) - loss(b) under plain and LPV, and its change; speaker-cluster bootstrap 95 % CI"""
    spk = df.speaker_id.values
    us = np.unique(spk)
    idx = {u: np.where(spk == u)[0] for u in us}

    def stat(ix):
        g = grp[ix]
        ma, mb = g == a, g == b
        if not ma.any() or not mb.any():
            return np.nan, np.nan, np.nan
        g0 = y0[ix][ma].mean() - y0[ix][mb].mean()
        g1 = y1[ix][ma].mean() - y1[ix][mb].mean()
        return g0, g1, g1 - g0
    full = stat(np.arange(len(df)))
    bs = []
    for _ in range(B):
        ix = np.concatenate([idx[u] for u in RNG.choice(us, len(us))])
        bs.append(stat(ix))
    bs = np.array(bs)
    ci = [np.nanpercentile(bs[:, j], [2.5, 97.5]).tolist() for j in range(3)]
    return {"gap_plain": full[0], "gap_lpv": full[1], "change": full[2], "ci_plain": ci[0], "ci_lpv": ci[1],
            "ci_change": ci[2], "p_change": float(2 * min((bs[:, 2] <= 0).mean(), (bs[:, 2] >= 0).mean()))}


def part_bcd(corpus, df, keys, out):
    import statsmodels.api as sm
    d = corpus_dir(corpus)
    df = df.copy()
    for c in ("local_rate_wps", "f0_sd_st", "int_mean_db", "dur_s"):
        df[f"z_{c}"] = (df[c] - df[c].mean()) / df[c].std()
    df["rate_grp"] = speaker_rate(df).values
    stack, disp, het = [], {}, {}
    for L in LS:
        r = resume(d / f"bias_lpv{L}_lpv.jsonl")
        if not r:
            continue
        y0 = lost(df, {k: r[k]["asr_none"] for k in keys})
        y1 = lost(df, {k: r[k]["asr_memllm"] for k in keys})
        # B: who is rescued
        m = y0 == 1
        s = df[m].copy()
        s["rescued"] = (y1[m] == 0).astype(float)
        s["listener"] = L
        stack.append(s)
        # C: disparities
        groups = {"rate": ("rate_grp", "fast", "slow")}
        if corpus == "epic":
            groups.update({"impromptu_vs_read": ("delivery_mode", "impromptu", "read-out"),
                           "mixed_vs_read": ("delivery_mode", "mixed", "read-out"),
                           "female_vs_male": ("speaker_sex", "female", "male")})
        disp[L] = {g: cluster_boot(df, y0, y1, df[c].astype(str).values, a, b) for g, (c, a, b) in groups.items()}
        for g, (c, a, b) in groups.items():
            ga = df[c].astype(str).values
            disp[L][g].update({"loss_plain": {a: float(y0[ga == a].mean()), b: float(y0[ga == b].mean())},
                               "loss_lpv": {a: float(y1[ga == a].mean()), b: float(y1[ga == b].mean())}})
        # D: heterogeneity of the per-speaker gain
        gain = y0 - y1
        spk = df.speaker_id.values
        cnt = pd.Series(spk).value_counts()
        ok = np.isin(spk, cnt[cnt >= 10].index)

        def between(gv, sv):
            t = pd.DataFrame({"g": gv, "s": sv}).groupby("s").g.agg(["mean", "size"])
            return float(np.average((t["mean"] - gv.mean()) ** 2, weights=t["size"]))
        obs = between(gain[ok], spk[ok])
        null = [between(gain[ok], RNG.permutation(spk[ok])) for _ in range(500)]
        per = pd.DataFrame({"g": gain[ok], "s": spk[ok]}).groupby("s").g.mean()
        het[L] = {"n_speakers": int(ok.sum() and per.size), "between_var": obs, "null_mean": float(np.mean(null)),
                  "p": float((1 + sum(n >= obs for n in null)) / (1 + len(null))),
                  "gain_q10_q50_q90": per.quantile([.1, .5, .9]).tolist(),
                  "share_speakers_gain_gt0": float((per > 0).mean()), "share_lt0": float((per < 0).mean())}
    S = pd.concat(stack, ignore_index=True)
    cov = {"z_local_rate_wps": "speech rate (z)", "z_f0_sd_st": "F0 variability (z)",
           "z_int_mean_db": "intensity (z)", "z_dur_s": "segment duration (z)", "lex_logfreq": "word frequency",
           "lex_len": "word length", "lex_propn": "proper noun"}
    if corpus == "epic":
        S["impromptu"] = (S.delivery_mode == "impromptu").astype(float)
        S["mixed"] = (S.delivery_mode == "mixed").astype(float)
        S["female"] = (S.speaker_sex == "female").astype(float)
        S["disfl"] = ((S.ann_fpause_adjacent.fillna(0) > 0) | (S.ann_trunc.fillna(0) > 0) |
                      (S.ann_mispr.fillna(0) > 0)).astype(float)
        cov.update({"impromptu": "impromptu (vs read-out)", "mixed": "mixed (vs read-out)", "female": "female",
                    "disfl": "disfluency at the word"})
    X = S[list(cov)].astype(float)
    X = X.fillna(X.median())
    for c in ("lex_logfreq", "lex_len"):
        X[c] = (X[c] - X[c].mean()) / X[c].std()
    X = pd.concat([X, pd.get_dummies(S.listener, prefix="L", drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X)
    fit = sm.Logit(S.rescued.values, X).fit(disp=0, cov_type="cluster",
                                             cov_kwds={"groups": pd.factorize(S.speaker_id)[0]})
    p = {c: float(fit.pvalues[c]) for c in cov}
    ph = holm(p)
    out["B"][corpus] = {"n_lost": int(len(S)), "rescue_rate": float(S.rescued.mean()),
                        "coef": {cov[c]: {"OR": float(np.exp(fit.params[c])), "p": p[c], "p_holm": ph[c]}
                                 for c in cov}}
    out["C"][corpus] = disp
    out["D"][corpus] = het


def md(o: dict) -> str:
    L = ["# exp63 analyses\n", "## A. Edit precision and unheard terms\n"]
    for c, a in o["A"].items():
        L.append(f"\n### {c} (unheard units {a['n_unheard']})\n\n| listener | system | added tokens | precision | "
                 "unheard written (plain) |\n|---|---|---|---|---|")
        for r in a["rows"]:
            L.append(f"| {r['listener']} | {r['system']} | {r['added_tokens']} | {100*r['edit_precision']:.1f} | "
                     f"{100*r['unheard_written']:.1f} ({100*r['unheard_written_plain']:.1f}) |")
    L.append("\n## B. Who is rescued (memllm, lost units, odds ratios, speaker-clustered, Holm)\n")
    for c, b in o["B"].items():
        L.append(f"\n### {c}: {b['n_lost']} lost units, rescue {100*b['rescue_rate']:.1f}%\n\n| covariate | OR | p | "
                 "p Holm |\n|---|---|---|---|")
        for k, v in b["coef"].items():
            L.append(f"| {k} | {v['OR']:.2f} | {v['p']:.2g} | {v['p_holm']:.2g} |")
    L.append("\n## C. Speaker-group gaps in term loss (pp), plain -> LPV memllm, speaker-bootstrap 95% CI\n")
    for c, by in o["C"].items():
        L.append(f"\n### {c}\n\n| listener | gap | plain | LPV | change [CI] | p |\n|---|---|---|---|---|---|")
        for l, gs in by.items():
            for g, v in gs.items():
                L.append(f"| {l} | {g} | {100*v['gap_plain']:+.1f} | {100*v['gap_lpv']:+.1f} | {100*v['change']:+.1f} "
                         f"[{100*v['ci_change'][0]:+.1f}, {100*v['ci_change'][1]:+.1f}] | {v['p_change']:.2g} |")
    L.append("\n## D. Speaker heterogeneity of the gain (speakers with >= 10 units)\n\n| corpus | listener | between-var "
             "x1e3 | null x1e3 | p | gain q10/q50/q90 (pp) | speakers gain>0 / <0 |\n|---|---|---|---|---|---|---|")
    for c, by in o["D"].items():
        for l, v in by.items():
            q = v["gain_q10_q50_q90"]
            L.append(f"| {c} | {l} | {1e3*v['between_var']:.2f} | {1e3*v['null_mean']:.2f} | {v['p']:.3f} | "
                     f"{100*q[0]:.1f} / {100*q[1]:.1f} / {100*q[2]:.1f} | {100*v['share_speakers_gain_gt0']:.0f}% / "
                     f"{100*v['share_lt0']:.0f}% |")
    return "\n".join(L) + "\n"


def main() -> int:
    o = {"generated": datetime.now().isoformat(timespec="seconds"), "A": {}, "B": {}, "C": {}, "D": {}}
    for c in C3:
        df, words, keys = units(c)
        part_a(c, df, words, keys, o)
        part_bcd(c, df, keys, o)
        print("done", c, flush=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / f"results/analysis_{ts}.json").write_text(json.dumps(o, indent=1, default=float))
    (HERE / f"results/analysis_{ts}.md").write_text(md(o))
    print(md(o))
    return 0


if __name__ == "__main__":
    sys.exit(main())
