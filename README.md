<div align="center">

# Listen, Propose, Verify

### Recovering lost domain terms in cascaded speech translation

<p>
<img alt="Python" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white">
<img alt="Training-free" src="https://img.shields.io/badge/repair-training--free-2ea44f">
<img alt="Language pair" src="https://img.shields.io/badge/es%20→%20en-speech%20translation-8A2BE2">
<img alt="Status" src="https://img.shields.io/badge/status-under%20review-orange">
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

<a href="https://listen-propose-verify.vercel.app"><img alt="Try the interactive demo" src="https://img.shields.io/badge/%E2%96%B6%20Try%20the%20interactive%20demo-listen--propose--verify.vercel.app-E8590C?style=for-the-badge"></a>

**Step through three real Europarl-ST sentences: hear the audio, see what the recognizer wrote, which terms were
proposed, and how the verifier scored each one.**

<img src="web/public/img/overview.png" alt="Listen-Propose-Verify: a listener transcribes the speech, a term memory and a language model propose candidates, and a CTC verifier listens to the audio again before the transcript is translated" width="860">

</div>

In a cascade, a domain term that the recognizer mishears cannot be restored by the translator: Whisper base writes
*la bajada de la lanzel* for *la bajada del **arancel***, and the English reads "the decrease in the price of lanzel".
**Listen–Propose–Verify (LPV)** repairs the transcript between recognizer and translator, with no training and no
access to the recognizer's internals:

1. **Listen.** Any recognizer (the *listener*) transcribes the speech. LPV reads only this one-best transcript.
2. **Propose.** A *term memory* (key words and labelled terms of other sitting days) and a *language model*
   (Qwen2.5-7B) suggest candidates for terms that may have been missed.
3. **Verify.** A separate character-level CTC model (wav2vec 2.0, XLSR-53 Spanish) listens to the same audio again.
   A candidate is accepted only if the audio prefers the edited sentence both to the original words and to deleting
   them. Then the repaired transcript goes to the translator.

The paper also introduces a **said, written and heard audit**: in an edited parliamentary record, about half of the
non-spelling term losses of a strong recognizer are words that were never said as written, so a repair should be
judged on what was said, not only on what the reference wrote.

## How it works

For a candidate *c*, the verifier spots the best span of frames that reads *c* (spotting score *s*, framed by word
separators), aligns the transcript to find the words under that span, and compares three sentence likelihoods under
its CTC posteriors: the transcript *H*, the edited transcript *H′*, and *H⁻* with the replaced words deleted.

```
Δ     = log P(H′ | audio) − log P(H  | audio)     the edit fits the audio better than the original
Δdel  = log P(H′ | audio) − log P(H⁻ | audio)     the term explains the frames better than deleting the words
accept if  s > c_min  and  Δ > δ  and  Δdel > 0
```

The deletion contrast is what keeps the repair faithful: if the recognizer wrote words that were never said, deleting
them already improves the score, so almost any replacement would pass Δ. The two thresholds (δ, c_min) are set once
per recognizer on 20 calibration speeches and never re-tuned.

## Results

Three Spanish–English corpora (EPIC v2.0, Europarl-ST v1.1, CoVoST 2), nine recognizers of three architectures
(Whisper tiny to large-v3, XLSR-53 and MMS-1B CTC, Granite-speech, SeamlessM4T v2), NLLB-200 3.3B and 600M
translators.

| | EPIC | Europarl-ST | CoVoST 2 |
|---|---:|---:|---:|
| Whisper base, exact term loss | 28.2 % | 24.6 % | 45.7 % |
| + LPV, memory of earlier days + LLM | **22.7 %** | **16.9 %** | **34.6 %** |
| correct terms broken by an edit (any listener) | ≤ 0.8 % | ≤ 0.8 % | ≤ 0.8 % |

- LPV lowers the term loss of **every listener on every corpus**; 24 of 27 gains survive a speaker-cluster
  bootstrap with Holm correction.
- The same language-model corrections **without** the acoustic check break 1–9 % of the correct terms; checked, at
  most 0.16 %.
- A glossary prompt prepared from the records of other sitting days barely helps Whisper base and makes Whisper
  large-v3 worse; LPV does
  better with the same records.
- For the smallest recognizers, about half or more of the gain reaches the **English translation**.
- Whisper base + verifier runs at about 33× faster than real time in 1.5 GB of GPU memory (Whisper large-v3: 7.0 GB).

## Reproducing

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download es_core_news_md
export HF_HUB_CACHE=/path/to/hf_cache     # models come from the Hugging Face Hub
```

Corpora are not redistributed (see their licences). Place them under `data/journal/` as built by `exp50`
(EPIC), `exp55` and `exp59` (Europarl-ST, CoVoST 2). Then, for one listener (`base` shown; `tiny`, `small`,
`medium`, `large`, `ctc300`, `mms`, `granite`, `seamless` work the same way):

```bash
# 1  domain terms, prompt baselines and the reference audit
python experiments/exp60_journal_terms/terms.py epic europarlst_full covost2_all
python experiments/exp61_bias_matrix/whisper_bias.py --corpus epic --docs eval --w 2 --arms none,oracle --tag main
python experiments/exp62_reference_audit/audit.py

# 2  LPV: listen -> propose -> trace (spot, localize, score every candidate) on each corpus
experiments/exp63_lpv/chain.sh base                                  # listen.py, llm_propose.py, trace.py
python experiments/exp63_lpv/trace.py --corpus epic --listener base --docs cal

# 3  calibrate once on the 20 EPIC calibration speeches, decode, translate
python experiments/exp63_lpv/calibrate.py --listener base
python experiments/exp63_lpv/decode.py --corpus epic --listener base --tag lpv \
       --chosen experiments/exp63_lpv/results/chosen_base.json --ablations
python experiments/exp63_lpv/lpv_mt.py --corpus epic --listener base --tag lpv

# 4  scoring, statistics, memory restrictions and checks
python experiments/exp63_lpv/report.py          # term loss, harm, McNemar, WER, English
python experiments/exp63_lpv/analysis.py        # edit precision, rescue regression, speaker groups
python experiments/exp63_lpv/robust.py          # speaker-cluster bootstrap + Holm, sensitivity
python experiments/exp63_lpv/trace_mem.py --corpus epic --listener base && python experiments/exp63_lpv/ablate.py
python experiments/exp63_lpv/refree.py          # memory from recognizer transcripts, spot-then-prompt
python experiments/exp63_lpv/model_check.py     # Whisper large-v3 check of accepted edits, alignment check
python experiments/exp63_lpv/paper_tables_lpv.py
```

`finish.sh` and `*_chain.sh` are the exact orchestration we ran on two GPU servers (paths are site-specific).
`export_demo.py --out web` writes the data and audio of the walk-through. To preview the site: `cd web && npm install && npm run dev`.
For GitHub Pages: `NEXT_PUBLIC_BASE_PATH=/listen-propose-verify npm run build` and copy `web/out/` to `docs/`.

## Repository map

```
listen-propose-verify/
├── web/                            project page and walk-through (Next.js), live at listen-propose-verify.vercel.app
├── docs/                           static export of web/ served by GitHub Pages
├── experiments/
│   ├── exp50_journal_build/        EPIC units, sentences, speaker metadata
│   ├── exp51_journal_cascade/      Whisper and CTC recognition -> NLLB cascade
│   ├── exp52_journal_features/     delivery features: rate, pauses, disfluency, eGeMAPS, WavLM
│   ├── exp53_journal_labels/       term-level loss labels per stage
│   ├── exp54_journal_predict/      delivery effects and speaker-grouped prediction (Supplementary S1)
│   ├── exp55_journal_crosscorpus/  Europarl-ST / CoVoST 2 build and labels
│   ├── exp56_journal_groups/       speaker-group effects
│   ├── exp57_journal_speaker_state/ speaker-state features
│   ├── exp58_journal_judge/        LLM meaning judge and its validation
│   ├── exp59_journal_scale/        whole-set scaling and replication
│   ├── exp60_journal_terms/        domain-term definition and the prepared glossary
│   ├── exp61_bias_matrix/          prompt and logit biasing baselines, evaluation helpers
│   ├── exp62_reference_audit/      the said, written and heard audit (witness recognizers)
│   └── exp63_lpv/                  Listen-Propose-Verify: listeners, proposers, verifier, calibration, analyses
├── methods/discovery/              term discovery from recognizer uncertainty (companion study)
├── requirements.txt
└── README.md
```

## Data and licences

The code is MIT-licensed. EPIC v2.0 is distributed under CC BY-NC 4.0; Europarl-ST and CoVoST 2 are available from
their authors. The three audio excerpts in `web/public/audio/` are from Europarl-ST v1.1 (European Parliament speech,
CC BY-NC 4.0) and are included only for the walk-through. The labelled term lists, repaired transcripts and their
translations are released with the paper.

## Citation

```bibtex
@article{guragain2026lpv,
  title   = {Listen, Propose, Verify: Recovering Lost Domain Terms in Cascaded Speech Translation},
  author  = {Guragain, Anmol and Dahal, Santosh and Bellver-Soler, Jaime and de C{\'o}rdoba, Ricardo and D'Haro, Luis Fernando},
  journal = {Computer Speech \& Language},
  note    = {Under review},
  year    = {2026}
}
```
