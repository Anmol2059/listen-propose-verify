<div align="center">

# 🗣️ → 📝 → 🌐 &nbsp; Where Terms Get Lost

### Speaker delivery, recognition, translation and interpreting — tracing domain terms through speech translation

<p>
<img alt="Python" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white">
<img alt="Transformers" src="https://img.shields.io/badge/🤗%20Transformers-4.57-FFD21E">
<img alt="Training-free" src="https://img.shields.io/badge/ASR%20%26%20MT-training--free-2ea44f">
<img alt="Language pair" src="https://img.shields.io/badge/es%20→%20en-speech%20translation-8A2BE2">
<img alt="Status" src="https://img.shields.io/badge/status-under%20submission-orange">
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

**Companion code for our journal submission to *Computer Speech & Language*,<br>
special issue “Speaker Characterization Beyond Words”.**

[Question](#-the-question) •
[Pipeline](#-pipeline) •
[Data](#-corpora) •
[Findings](#-findings-preliminary) •
[Repository](#-repository-map) •
[Reproduce](#-reproducing) •
[Citation](#-citation)

</div>

---

## 🎯 The question

A Spanish speaker in the European Parliament says *“el informe Sterckx sobre la CICAA”*.
Will the recogniser write the name? Will the translator keep the term? Will the interpreter?
And **does how the person speaks** — speaking rate, impromptu vs read delivery, disfluencies, prosody — decide where the term gets lost?

We follow every **domain term** of every speech through four routes and ask three questions:

| | Question | How |
|---|---|---|
| **E1** | *Where* are domain terms lost — recognition, translation, the cascade, or the human interpreter? | stage-wise term loss on identical units, judged for meaning |
| **E2** | *Who* loses them — do speaker and delivery characteristics predict the loss beyond lexical difficulty and model uncertainty? | GLM effects (Holm), speaker-grouped CV ladders, speaker groups |
| **E3** | *Can it be recovered without training?* | glossary biasing of four model families, oracle vs realistic glossaries |

Nothing is fine-tuned: recognisers and translators are used off the shelf, and only the predictors of E2 are fitted.

## 🧭 Pipeline

```mermaid
flowchart LR
    A["🎙️ Speech<br/>EPIC · Europarl-ST · CoVoST 2"] --> B["Gold transcript<br/>+ MMS forced alignment"]
    B --> C["Domain terms<br/>keyness G² + Bonferroni<br/>→ LLM verification in context"]
    A --> D["Recognition<br/>Whisper large-v3 / base"]
    D --> E["Translation<br/>NLLB-200 3.3B"]
    B --> F["Translation of gold text<br/>NLLB-200 3.3B"]
    A --> G["Human interpreter<br/>(EPIC)"]
    C --> H{"Term kept?<br/>exact form + LLM judge<br/>(blind-validated)"}
    D --> H
    E --> H
    F --> H
    G --> H
    A --> I["Delivery features<br/>rate · pauses · disfluency<br/>eGeMAPS · WavLM"]
    H --> J["E1 where · E2 who"]
    I --> J
    C --> K["Glossaries<br/>oracle · SUGD · TF-IDF · LLM · fusion · preparation"]
    K --> L["E3 training-free biasing<br/>Whisper · SeamlessM4T · NLLB · Qwen2.5"]
```

## 📚 Corpora

Every analysis runs on the **whole** set, with the same pipeline on every corpus.

| Corpus | Speech | Size | Reference | Role |
|---|---|---|---|---|
| **EPIC** (Spanish ↔ English, EP plenary) | spontaneous & read parliamentary speech | 126 speeches · 2,310 sentences (20 speeches held out for calibration) | professional simultaneous **interpreter** | main corpus, human vs machine |
| **Europarl-ST v1.1** es→en | parliamentary speech | 11,165 segments · 1,135 speeches · 85 speakers | reference translation | replication at scale |
| **CoVoST 2** es→en (test) | read Wikipedia-style sentences (Common Voice) | 13,221 utterances | reference translation | out-of-domain contrast / negative control |

Corpora are **not** redistributed here; see each corpus’ licence. The MIT licence covers the code only.

## 🧪 Systems

| Stage | Model | Training-free intervention |
|---|---|---|
| Recognition | Whisper **large-v3** and **base** (OpenAI) | logit bias (`SequenceBiasLogitsProcessor`) · decoder prompt |
| Direct ST / ASR | SeamlessM4T v2 large (Meta) | logit bias on both outputs |
| Translation | NLLB-200 3.3B (Meta) | logit bias on the term’s English form |
| LLM translation | Qwen2.5-14B-Instruct | glossary in the prompt |
| Term verifier / judge | Qwen2.5-32B-Instruct | — (validated against blind human-style labels, Gemini, κ reported) |
| Delivery | MMS forced alignment · eGeMAPS (openSMILE) · Praat · WavLM | — |

Bias weights are **calibrated once per decoder on 20 held-out EPIC speeches** with one rule, then frozen for every corpus.

## 📊 Findings (preliminary)

> Numbers below are from the current whole-set runs and may still move slightly; the paper has the final tables.

**Where are domain terms lost?** Judged meaning loss on *identical* units (terms whose English form occurs in the reference), Whisper large-v3 + NLLB-200:

| Corpus | 🎙️ Recognition | 🌐 MT of gold text | 🔗 Cascade (MT of ASR) |
|---|---:|---:|---:|
| EPIC | 2.7 % | 1.3 % | 4.7 % |
| Europarl-ST | 3.3 % | 2.7 % | 8.5 % |
| CoVoST 2 | **5.7 %** | 0.8 % | 12.0 % |

- On **parliamentary speech** recognition and translation lose domain terms at **similar** rates (difference n.s.), and the **cascade loses more than either stage alone**.
- On **read, open-domain sentences** (CoVoST 2) recognition dominates (p < 10⁻³⁰).
- An automatic judge must be validated: our first recognition judge over-called phonetic spellings (*Aston* for *Ashton*) as errors (κ 0.23 against blind labels); a deterministic orthographic correction brings it to κ 0.67 on a held-out blind set.

**Can transcript-based term discovery feed a realistic glossary?** The discovery methods (uncertainty-guided SUGD, TF-IDF, LLM proposal, their fusion) propose only words the recogniser *wrote*, and cover **≤ 10 %** of the terms that recognition actually loses — the gap between an oracle glossary and a realistic one is a *discovery* problem, not a biasing one.

## 🗂️ Repository map

```
where-terms-get-lost/
├── experiments/
│   ├── exp50_journal_build/        EPIC units, sentences, speaker metadata
│   ├── exp51_journal_cascade/      Whisper (5 sizes) + CTC → NLLB cascade, SUGD signals
│   ├── exp52_journal_features/     delivery features: rate, pauses, disfluency, eGeMAPS, WavLM
│   ├── exp53_journal_labels/       term-level loss labels per stage (stemmed English content core)
│   ├── exp54_journal_predict/      E1 GLM effects (Holm) + E2 speaker-grouped CV ladder
│   ├── exp55_journal_crosscorpus/  Europarl-ST / CoVoST 2 build, labels, cross-corpus prediction
│   ├── exp56_journal_groups/       speaker-group effects (delivery mode, rate × interpreter)
│   ├── exp57_journal_speaker_state/ speaker-state (affect) features
│   ├── exp58_journal_judge/        LLM meaning judge (Qwen2.5-32B), Gemini cross-check, orthographic fix
│   ├── exp59_journal_scale/        whole-set scaling, replication, orchestration (master_*.sh)
│   ├── exp60_journal_terms/        domain-term definition, verifier, discovery lists, preparation glossary
│   └── exp61_bias_matrix/          training-free biasing matrix: calibration, 4 systems, evaluation
├── methods/discovery/              SUGD · TF-IDF · LLM proposal · reciprocal-rank fusion
├── requirements.txt
└── README.md
```

<details>
<summary><b>Statistics used throughout</b></summary>

| What | Test |
|---|---|
| Domain-term candidates | Dunning log-likelihood G² vs OpenSubtitles-2018 Spanish, Bonferroni p < 0.05, ≥ 4× relative frequency, or Zipf < 4 |
| Term verification / meaning judge | Cohen’s κ against blind labels (fresh samples, labelled before seeing verdicts) |
| Stage and bias comparisons | exact McNemar on paired units; 95 % **speaker-cluster** bootstrap CIs |
| Bias matrix | Holm-adjusted p over every biased arm (one family) |
| Delivery effects | GLM odds ratios with lexical + uncertainty controls, Holm-corrected |
| Prediction | LightGBM, speaker-grouped 5-fold CV, AUC with cluster bootstrap |
| Sensitivity | every analysis repeated under alternative term definitions (unverified candidates, corpus-independent rare words, each discovery list) |

</details>

## 🔁 Reproducing

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download es_core_news_md
export HF_HUB_CACHE=/path/to/hf_cache        # models are pulled from the Hugging Face Hub
```

Place the corpora under `data/` (built by `exp50` / `exp55` / `exp59`), then run the stages in order:

```bash
# 1  build → units & delivery features → cascade → labels   (--corpus europarlst_full | covost2_all for the others)
python experiments/exp50_journal_build/build.py
python experiments/exp52_journal_features/run.py --part units
python experiments/exp52_journal_features/run.py --part prosody
python experiments/exp52_journal_features/run.py --part ssl
python experiments/exp51_journal_cascade/run.py --model large-v3 --terms
python experiments/exp53_journal_labels/run.py --model large-v3

# 2  domain terms: statistical candidates → discovery lists → LLM verification
python experiments/exp60_journal_terms/terms.py           epic europarlst_full covost2_all
python experiments/exp60_journal_terms/sugd_terms.py      epic europarlst_full covost2_all
python experiments/exp60_journal_terms/llm_terms.py       epic europarlst_full covost2_all
python experiments/exp60_journal_terms/discovery_terms.py epic europarlst_full covost2_all
python experiments/exp60_journal_terms/gloss_en.py        epic europarlst_full covost2_all
python experiments/exp60_journal_terms/verify_terms.py    epic europarlst_full covost2_all

# 3  meaning judge → E1 / E2
python experiments/exp58_journal_judge/run.py --part labels --judge qwen32
python experiments/exp59_journal_scale/replicate.py --kind gbm --termdef term_domain --models large-v3,base
python experiments/exp54_journal_predict/run.py --model large-v3 --subset term_domain

# 4  E3: calibrate once, bias every system, evaluate
python experiments/exp61_bias_matrix/choose_w.py
python experiments/exp61_bias_matrix/whisper_bias.py --corpus epic --docs eval --w 2 --arms none,oracle,sugd,tfidf,llm,fused --tag main
python experiments/exp61_bias_matrix/evaluate.py --tag main
```

`ASR=base` switches the whole chain to Whisper base. The `master_*.sh` / `thau06_*.sh` scripts are the exact
orchestration we ran on two GPU servers (paths are site-specific; adapt before use).

## 📝 Citation

```bibtex
@article{guragain2026wheretermsgetlost,
  title   = {Where Terms Get Lost: Speaker Delivery and Domain-Term Loss in Speech Translation},
  author  = {Guragain, Anmol and others},
  journal = {Computer Speech \& Language},
  note    = {Under review},
  year    = {2026}
}
```

## ⚖️ License

Code released under the [MIT License](LICENSE). The corpora (EPIC, Europarl-ST, CoVoST 2) and the pretrained
models keep their own licences and terms of use.

<div align="center">
<sub>Training-free · whole datasets · same pipeline on every corpus · negative results reported</sub>
</div>
