"""Explainer video of Listen-Propose-Verify on three real Europarl-ST sentences (Whisper base listener).

All transcripts, candidates, frame spans and scores are read from the stored run (lpv_trace_base, bias_lpvbase_lpv,
bias_lpvbasemt_lpv); the audio is the corpus audio of each sentence. Example 2's "said" form comes from the blind
listening check of the audit (clip L013, judged "not said as written").

    venv/bin/python experiments/exp63_lpv/make_video.py [--still SECONDS]   # --still: write one PNG frame only
Writes journal_csl/video/lpv_explainer.mp4.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from lpv_core import corpus_dir, load_corpus, resume  # noqa: E402

W, H, FPS = 1920, 1080, 30
OUT = REPO / "journal_csl/video"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_fc = {}


def F(size, bold=False):
    k = (size, bold)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FONTB if bold else FONT, size)
    return _fc[k]


BG = (250, 248, 244)
INK = (33, 39, 48)
GREY = (125, 131, 140)
LIGHT = (196, 200, 206)
TEAL = (28, 140, 130)
TEALL = (214, 240, 236)
RED = (205, 62, 58)
REDL = (252, 225, 222)
GREEN = (38, 150, 84)
GREENL = (219, 243, 227)
BLUE = (52, 98, 190)
BLUEL = (224, 234, 250)
PEACH = (236, 150, 92)
PEACHL = (253, 237, 222)
PANEL = (255, 255, 255)


def mix(c, bg, a):
    return tuple(int(round(bg[i] + (c[i] - bg[i]) * a)) for i in range(3))


def ease(t, t0, d=0.6):
    if t <= t0:
        return 0.0
    if t >= t0 + d:
        return 1.0
    x = (t - t0) / d
    return x * x * (3 - 2 * x)


_ic = {}
# Flat glyphs drawn here (no raster art, no generated images); same aspect ratios as the earlier icon files so the
# layout is unchanged. Names are kept for the call sites.
ASPECT = {"people/speaker_lectern.png": 0.89, "people/listener_headphones.png": 1.04, "arch/verifier.png": 1.54,
          "arch/llm_proposer.png": 1.2, "arch/term_memory.png": 1.28, "arch/accept.png": 1.04,
          "arch/reject.png": 1.04}


def glyph(name, w, h):
    S = 4
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    W_, H_ = w * S, h * S
    lw = max(2, int(0.045 * H_))
    if name == "people/speaker_lectern.png":  # microphone with sound arcs to the right (towards the recognizer)
        cx = 0.36 * W_
        d.rounded_rectangle((cx - 0.16 * W_, 0.10 * H_, cx + 0.16 * W_, 0.52 * H_), int(0.16 * W_), fill=INK)
        d.arc((cx - 0.27 * W_, 0.22 * H_, cx + 0.27 * W_, 0.66 * H_), 0, 180, fill=INK, width=lw)
        d.line((cx, 0.66 * H_, cx, 0.84 * H_), fill=INK, width=lw)
        d.line((cx - 0.2 * W_, 0.86 * H_, cx + 0.2 * W_, 0.86 * H_), fill=INK, width=lw)
        for i, r in enumerate((0.16, 0.27, 0.38)):
            d.arc((cx + 0.1 * W_ - r * H_, 0.31 * H_ - r * H_, cx + 0.1 * W_ + r * H_, 0.31 * H_ + r * H_),
                  -40, 40, fill=TEAL, width=lw)
    elif name == "people/listener_headphones.png":  # headphones
        d.arc((0.14 * W_, 0.10 * H_, 0.86 * W_, 0.84 * H_), 180, 360, fill=INK, width=int(1.4 * lw))
        for x0 in (0.08, 0.72):
            d.rounded_rectangle((x0 * W_, 0.44 * H_, (x0 + 0.2) * W_, 0.86 * H_), int(0.07 * W_), fill=INK)
        d.rounded_rectangle((0.30 * W_, 0.56 * H_, 0.70 * W_, 0.74 * H_), int(0.06 * W_), fill=TEALL)
        for i, x in enumerate((0.38, 0.46, 0.54, 0.62)):
            hh = (0.05, 0.08, 0.06, 0.04)[i] * H_
            d.line((x * W_, 0.65 * H_ - hh, x * W_, 0.65 * H_ + hh), fill=TEAL, width=lw)
    elif name == "arch/verifier.png":  # waveform under a magnifier with a check mark
        for i, hh in enumerate((0.10, 0.22, 0.34, 0.18, 0.40, 0.26, 0.14, 0.30, 0.20, 0.10)):
            x = (0.06 + 0.055 * i) * W_
            d.line((x, (0.5 - hh) * H_, x, (0.5 + hh) * H_), fill=GREY, width=lw)
        cx, cy, r = 0.68 * W_, 0.42 * H_, 0.30 * H_
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=TEALL, outline=TEAL, width=int(1.3 * lw))
        d.line((cx + 0.7 * r, cy + 0.7 * r, cx + 1.45 * r, cy + 1.45 * r), fill=TEAL, width=int(2 * lw))
        d.line((cx - 0.45 * r, cy, cx - 0.1 * r, cy + 0.38 * r, cx + 0.5 * r, cy - 0.35 * r), fill=TEAL,
               width=int(1.4 * lw), joint="curve")
    elif name == "arch/llm_proposer.png":  # speech bubble with a cursor of text lines
        d.rounded_rectangle((0.06 * W_, 0.08 * H_, 0.94 * W_, 0.72 * H_), int(0.14 * H_), fill=BLUEL, outline=BLUE,
                            width=lw)
        d.polygon([(0.24 * W_, 0.70 * H_), (0.20 * W_, 0.94 * H_), (0.42 * W_, 0.70 * H_)], fill=BLUE)
        for i, x1 in enumerate((0.80, 0.66, 0.74)):
            y = (0.24 + 0.15 * i) * H_
            d.line((0.20 * W_, y, x1 * W_, y), fill=BLUE, width=lw)
    elif name == "arch/term_memory.png":  # stacked cards
        for i in (2, 1, 0):
            o = 0.08 * i
            d.rounded_rectangle(((0.06 + o) * W_, (0.30 - o) * H_, (0.70 + o) * W_, (0.92 - o) * H_), int(0.06 * H_),
                                fill=PEACHL if i else (255, 255, 255), outline=PEACH, width=lw)
        for j in range(3):
            y = (0.34 + 0.12 * j) * H_
            d.line((0.28 * W_, y, (0.74 - 0.08 * j) * W_, y), fill=PEACH, width=lw)
    elif name in ("arch/accept.png", "arch/reject.png"):
        col = GREEN if name == "arch/accept.png" else RED
        d.ellipse((0.04 * W_, 0.04 * H_, 0.96 * W_, 0.96 * H_), fill=col)
        if name == "arch/accept.png":
            d.line((0.28 * W_, 0.52 * H_, 0.44 * W_, 0.68 * H_, 0.74 * W_, 0.34 * H_), fill=(255, 255, 255),
                   width=int(2.2 * lw), joint="curve")
        else:
            for a, b in (((0.32, 0.32), (0.68, 0.68)), ((0.68, 0.32), (0.32, 0.68))):
                d.line((a[0] * W_, a[1] * H_, b[0] * W_, b[1] * H_), fill=(255, 255, 255), width=int(2.2 * lw))
    return im.resize((w, h), Image.LANCZOS)


ICON = REPO / "journal_csl/figs/icons"
USE_IMAGES = True  # the small ChatGPT icons of journal_csl/figs/icons (disclosed); False: the drawn glyphs below


def icon(name, h, flip=False):
    k = (name, h, flip)
    if k not in _ic:
        if USE_IMAGES and (ICON / name).exists() and not name.startswith("people/"):  # no people: drawn glyphs
            im = Image.open(ICON / name).convert("RGBA")
            im = im.resize((int(im.width * h / im.height), h), Image.LANCZOS)
        else:
            im = glyph(name, int(round(h * ASPECT[name])), h)
        if flip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        _ic[k] = im
    return _ic[k]


def paste(img, name, x, y, h, a=1.0, flip=False):
    if a <= 0:
        return
    im = icon(name, h, flip)
    if a < 1:
        al = im.getchannel("A").point(lambda v: int(v * a))
        im = im.copy()
        im.putalpha(al)
    img.paste(im, (int(x), int(y)), im)


def text(d, xy, s, size=34, col=INK, a=1.0, bold=False, bg=BG, anchor="la"):
    if a <= 0:
        return
    d.text(xy, s, font=F(size, bold), fill=mix(col, bg, a), anchor=anchor)


def tw(s, size=34, bold=False):
    return F(size, bold).getlength(s)


def box(d, xy, fill, a=1.0, r=14, outline=None, bg=BG, width=2):
    if a <= 0:
        return
    d.rounded_rectangle(xy, r, fill=mix(fill, bg, a), outline=mix(outline, bg, a) if outline else None, width=width)


def rich(d, x, y, parts, size=34, a=1.0, bg=BG):
    """parts: list of (text, style); style in {None, 'grey', 'red', 'green', 'strike', 'blue', 'peach'}"""
    for s, st in parts:
        w = tw(s, size, st not in (None, "grey"))
        if st in ("red", "green", "blue", "peach", "strike"):
            fill = {"red": REDL, "green": GREENL, "blue": BLUEL, "peach": PEACHL, "strike": REDL}[st]
            box(d, (x - 6, y - 5, x + w + 6, y + size + 9), fill, a, r=8, bg=bg)
            col = {"red": RED, "green": GREEN, "blue": BLUE, "peach": PEACH, "strike": RED}[st]
            text(d, (x, y), s, size, col, a, True, bg=mix(fill, bg, a))
            if st == "strike":
                d.line((x - 4, y + size * 0.62, x + w + 4, y + size * 0.62), fill=mix(RED, bg, a), width=4)
        else:
            text(d, (x, y), s, size, GREY if st == "grey" else INK, a, bg=bg)
        x += w + tw(" ", size)
    return x


# ---------------------------------------------------------------------------------------------- data
def load():
    c = "europarlst_full"
    d = corpus_dir(c)
    sents, words, _ = load_corpus(c)
    S = {(s["session"], s["sent"]): s for s in sents}
    tr = {}
    for f in sorted(d.glob("lpv_trace_base*.jsonl")):
        tr.update(resume(f))
    lpv, mt = resume(d / "bias_lpvbase_lpv.jsonl"), resume(d / "bias_lpvbasemt_lpv.jsonl")
    ex = {}
    for name, k in (("arancel", ("en.20110202.18.3-255-000", 14)), ("cicaa", ("en.20120522.20.2-485-000", 6)),
                    ("pepinos", ("en.20110607.6.2-049-000", 2)),
                    ("marruecos", ("en.20101124.22.3-413", 11))):
        s = S[k]
        wav, sr = sf.read(str(d / "audio" / f"{k[0]}.wav"), dtype="float32")
        seg = wav[int(s["start"] * sr):int(s["end"] * sr)]
        ws = []
        for w in words[k]:
            if w["token"] in (".", ",", "(.)") or not any(ch.isalnum() for ch in w["token"]):
                continue
            ws.append([w["token"], None if w.get("start") is None else w["start"] - s["start"],
                       None if w.get("end") is None else w["end"] - s["start"]])
        for i, w in enumerate(ws):  # interpolate missing times (numbers)
            if w[1] is None:
                prev = next((x[2] for x in reversed(ws[:i]) if x[2] is not None), 0.0)
                nxt = next((x[1] for x in ws[i + 1:] if x[1] is not None), prev + 0.4)
                w[1], w[2] = prev, nxt
        ex[name] = {"key": k, "sent": s, "audio": seg, "sr": sr, "words": ws, "trace": tr[k],
                    "lpv": lpv[k], "mt": mt[k], "dur": s["end"] - s["start"]}
    chosen = json.loads((HERE / "results/chosen_base.json").read_text())["arms"]["memllm"]
    return ex, chosen


def cand(e, t):
    return next(x for x in e["trace"]["cands"] if x["t"] == t)


# ---------------------------------------------------------------------------------------------- pieces
def envelope(audio, n):
    b = np.array_split(np.abs(audio), n)
    v = np.array([x.max() if len(x) else 0 for x in b])
    return v / (v.max() + 1e-9)


class Wave:
    def __init__(self, audio, sr, x0, y0, x1, y1, t0=0.0, t1=None):
        self.sr, self.x0, self.y0, self.x1, self.y1 = sr, x0, y0, x1, y1
        self.t0 = t0
        self.t1 = t1 if t1 is not None else len(audio) / sr
        a = audio[int(t0 * sr):int(self.t1 * sr)]
        self.n = (x1 - x0) // 4
        self.env = envelope(a, self.n)

    def x(self, t):
        return self.x0 + (t - self.t0) / (self.t1 - self.t0) * (self.x1 - self.x0)

    def draw(self, d, a=1.0, play=None, col=BLUE, bg=PANEL, hl=()):
        box(d, (self.x0 - 18, self.y0 - 14, self.x1 + 18, self.y1 + 14), PANEL, a, r=16, outline=(225, 228, 232))
        for (h0, h1, hc, ha) in hl:
            box(d, (self.x(h0), self.y0 - 8, self.x(h1), self.y1 + 8), hc, ha * a, r=6, bg=PANEL)
        mid = (self.y0 + self.y1) / 2
        half = (self.y1 - self.y0) / 2 - 6
        for i, v in enumerate(self.env):
            x = self.x0 + i * 4 + 2
            t = self.t0 + i / self.n * (self.t1 - self.t0)
            c = col if (play is None or t <= play) else (178, 196, 232)
            h = max(2, v * half)
            d.line((x, mid - h, x, mid + h), fill=mix(c, bg, a), width=3)
        if play is not None and self.t0 <= play <= self.t1:
            px = self.x(play)
            d.line((px, self.y0 - 8, px, self.y1 + 8), fill=mix(RED, bg, a), width=3)


def header(d, num, title, step, a=1.0):
    box(d, (0, 0, W, 112), (238, 242, 246), a, r=0)
    text(d, (60, 28), f"Example {num}", 26, TEAL, a, True, bg=(238, 242, 246))
    text(d, (60, 60), title, 36, INK, a, True, bg=(238, 242, 246))
    steps = ["Listen", "Propose", "Verify", "Translate"]
    x = W - 60
    for i in reversed(range(4)):
        s = steps[i]
        w = tw(s, 26, True) + 40
        on = i == step
        box(d, (x - w, 34, x, 80), TEAL if on else (226, 231, 236), a, r=23, bg=(238, 242, 246))
        text(d, (x - w / 2, 57), s, 26, (255, 255, 255) if on else GREY, a, True,
             bg=TEAL if on else (226, 231, 236), anchor="mm")
        x -= w + 14
        if i:
            text(d, (x + 5, 57), "›", 30, LIGHT, a, True, bg=(238, 242, 246), anchor="mm")
            x -= 16


def caption(d, s, a=1.0):
    if not s or a <= 0:
        return
    box(d, (60, 990, W - 60, 1056), (36, 44, 56), a, r=18)
    text(d, (W / 2, 1023), s, 30, (255, 255, 255), a, bg=mix((36, 44, 56), BG, a), anchor="mm")


def karaoke(d, ws, x, y, play, size=32, maxw=1180, a=1.0, hl=None, lo=None, hi=None):
    """words lit as they are spoken; hl: set of tokens to highlight green; lo..hi: word index window to show"""
    lo = 0 if lo is None else lo
    hi = len(ws) if hi is None else hi
    parts = [("…", "grey")] if lo > 0 else []
    for i in range(lo, hi):
        w, t0, _ = ws[i]
        spoken = play is None or t0 <= play
        st = ("green" if (hl and w in hl) else None) if spoken else "grey"
        parts.append((w, st))
    if hi < len(ws):
        parts.append(("…", "grey"))
    rich(d, x, y, parts, size, a)


def row(d, y, label, a, size=22):
    text(d, (340, y + 4), label, size, GREY, a, True)


def chip(d, x, y, s, srcs, a, state=None, size=30):
    w = tw(s, size, True) + 36
    fill, col = {None: (PANEL, INK), "ok": (GREENL, GREEN), "no": (REDL, RED)}[state]
    box(d, (x, y, x + w, y + 54), fill, a, r=27, outline=(214, 218, 224))
    text(d, (x + 18, y + 9), s, size, col, a, True, bg=mix(fill, BG, a))
    text(d, (x + w + 12, y + 14), srcs, 22, GREY, a)
    return x + w


def bar(d, x, y, val, scale, a, label, sub):
    """horizontal score bar starting at x (zero); positive green to the right, negative red to the left"""
    L = abs(val) * scale
    col = GREEN if val > 0 else RED
    d.line((x, y - 10, x, y + 50), fill=mix(INK, BG, a), width=2)
    if val > 0:
        box(d, (x, y, x + L, y + 40), col, a, r=6)
    else:
        box(d, (x - L, y, x, y + 40), col, a, r=6)
    text(d, (x + (L + 14 if val > 0 else 14), y + 2), f"{label} = {val:+.1f}", 30, col, a, True)
    text(d, (x + (L + 14 if val > 0 else 14), y + 40), sub, 22, GREY, a)


# ---------------------------------------------------------------------------------------------- scenes
def scene_title(img, d, t, dur):
    a = ease(t, 0.2) * (1 - ease(t, dur - 0.6))
    paste(img, "people/speaker_lectern.png", 300, 330, 300, a)
    paste(img, "arch/verifier.png", 820, 400, 170, a)
    paste(img, "people/listener_headphones.png", 1360, 340, 280, a, flip=True)
    text(d, (W / 2, 140), "Listen · Propose · Verify", 64, INK, a, True, anchor="mm")
    text(d, (W / 2, 215), "how a small recognizer gets its domain terms back, without training", 34, GREY, a,
         anchor="mm")
    text(d, (W / 2, 760), "Three real sentences from Europarl-ST", 36, TEAL, a, True, anchor="mm")
    text(d, (W / 2, 812), "listener: Whisper base (74M)  ·  verifier: wav2vec 2.0 CTC (Spanish)  ·  translator: NLLB-200",
         28, GREY, a, anchor="mm")
    text(d, (W / 2, 870), "every transcript, candidate, frame span and score below is from the actual run",
         26, GREY, a * ease(t, 1.5), anchor="mm")


def ex1(img, d, t, e, chosen):
    """arancel: the term the listener missed"""
    a0 = ease(t, 0.0, 0.5)
    dur = e["dur"]
    play = min(t - 1.0, dur) if t > 1.0 else None
    step = 0 if t < 15 else 1 if t < 20.5 else 2 if t < 33 else 3
    header(d, 1, "A term the small recognizer missed", step, a0)
    paste(img, "people/speaker_lectern.png", 60, 170, 230, a0)
    wv = Wave(e["audio"], e["sr"], 340, 160, 1840, 300)
    wv.draw(d, a0, play if t < 33 else dur)
    ws = e["words"]
    lo, hi = 6, 19  # "en el año 2006 que la bajada del arancel iba a ser hasta los 75 euros"
    row(d, 320, "SAID", a0)
    karaoke(d, ws, 520, 350, play, 32, hl={"arancel"} if t > 11 else None, lo=lo, hi=hi)
    H = e["trace"]["H"].split()
    c = cand(e, "arancel")
    j1, j2 = c["j1"], c["j2"]
    a1 = ease(t, 6.5)
    row(d, 410, "WHISPER BASE WROTE" if t < 31 else "AFTER LPV", a1, 22)
    if t < 31:
        rich(d, 520, 440, [("…" + " ".join(H[j1 - 3:j1]), None), (" ".join(H[j1:j2]), "red"),
                           (" ".join(H[j2:j2 + 4]) + "…", None)], 32, a1)
    else:
        aa = ease(t, 31)
        rich(d, 520, 440, [("…" + " ".join(H[j1 - 3:j1]), None), ("arancel", "green"),
                           (" ".join(H[j2:j2 + 4]) + "…", None)], 32, aa)
    a2 = ease(t, 11.5)
    row(d, 500, "ENGLISH (NLLB)" if t < 34 else "ENGLISH AFTER LPV", a2, 22)
    mt0 = "…that the decrease in the price of lanzel would be up to EUR 75…"
    mt1 = "…that the tariff reduction would be up to EUR 75…"
    assert "decrease in the price of lanzel" in e["mt"]["mt_none"] and "tariff reduction" in e["mt"]["mt_memllm"]
    if t < 34:
        rich(d, 520, 530, [("…that the", None), ("decrease in the price of lanzel", "red"),
                           ("would be up to EUR 75…", None)], 32, a2)
    else:
        aa = ease(t, 34)
        rich(d, 520, 530, [("…that the", None), ("tariff reduction", "green"), ("would be up to EUR 75…", None)], 32, aa)
    # propose
    if 15 <= t < 21:
        ap = ease(t, 15) * (1 - ease(t, 20.5, 0.5))
        box(d, (60, 610, W - 60, 960), PEACHL, ap, r=22)
        paste(img, "arch/llm_proposer.png", 110, 640, 130, ap)
        text(d, (300, 660), "Language model", 32, INK, ap, True, bg=mix(PEACHL, BG, ap))
        text(d, (300, 702), "reads the transcript, names suspect words", 24, GREY, ap, bg=mix(PEACHL, BG, ap))
        paste(img, "arch/term_memory.png", 110, 800, 130, ap)
        text(d, (300, 815), "Term memory", 32, INK, ap, True, bg=mix(PEACHL, BG, ap))
        text(d, (300, 857), "entries: key words and labelled terms of other days", 24, GREY, ap, bg=mix(PEACHL, BG, ap))
        x = 900
        for i, (s, src) in enumerate((("arancel", "LLM + memory"), ("previstos", "memory"), ("basada", "memory"))):
            ai = ap * ease(t, 16 + i * 0.8)
            chip(d, 900, 670 + i * 90, s, src, ai)
    # verify
    if t >= 20.5:
        av = ease(t, 20.5) * (1 - ease(t, 33.5, 0.5))
        box(d, (60, 610, W - 60, 960), TEALL, av, r=22)
        paste(img, "arch/verifier.png", 100, 640, 120, av)
        text(d, (100, 770), "Verifier", 30, INK, av, True, bg=mix(TEALL, BG, av))
        text(d, (100, 806), "listens again", 22, GREY, av, bg=mix(TEALL, BG, av))
        # zoomed audio around the term: frames are 20 ms
        z0, z1 = 2.2, 3.7
        zw = Wave(e["audio"], e["sr"], 380, 650, 1240, 760, z0, z1)
        fa, fb = c["a"] * 0.02, (c["b"] + 1) * 0.02
        scan = ease(t, 21.2, 2.2)
        ag = ease(t, 23.4)
        hl = []
        if scan < 1:
            sc = z0 + scan * (z1 - z0)
            hl.append((sc - 0.04, sc + 0.04, (255, 228, 140), 0.8))
        else:
            hl.append((fa, fb, (180, 232, 200), ag))
        zw.draw(d, av, None, col=(70, 110, 190), bg=PANEL, hl=hl)
        # frame ticks
        for k in range(int(z0 / 0.02), int(z1 / 0.02) + 1, 5):
            x = zw.x(k * 0.02)
            d.line((x, 762, x, 772), fill=mix(LIGHT, PANEL, av), width=1)
        if scan >= 1:
            text(d, ((zw.x(fa) + zw.x(fb)) / 2, 628), "“arancel”", 24, GREEN, ag * av, True,
                 bg=mix(TEALL, BG, av), anchor="mm")
            text(d, (380, 790), f"Spot: the frames {c['a']}–{c['b']} ({fa:.2f}–{fb:.2f} s) read “arancel”, spotting score s = {c['cost']:.1f} (0 = perfect)",
                 24, INK, ag * av, bg=mix(TEALL, BG, av))
            al = ease(t, 25.0)
            text(d, (380, 826), "Locate: Whisper wrote “la lanzel” in exactly these frames, so that is what the edit replaces",
                 24, INK, al * av, bg=mix(TEALL, BG, av))
        # rejected memory terms
        for i, s in enumerate(("previstos", "basada")):
            ci = cand(e, s)
            ar = ease(t, 24.2 + i * 0.6) * av
            chip(d, 1290, 650 + i * 70, s, f"s = {ci['cost']:.1f}, below the floor {chosen[1]}", ar, "no", 26)
        # scores
        asg = ease(t, 26.5) * av
        bar(d, 400, 870, c["delta"], 7, asg, "Δ", "edited vs original sentence")
        bar(d, 1040, 870, c["ddel"], 4.0, asg * ease(t, 27.3), "Δdel", "edited vs deleting “la lanzel”")
        aok = ease(t, 28.8) * av
        paste(img, "arch/accept.png", 100, 860, 80, aok)
    if t >= 33.5:
        aw = ease(t, 33.5)
        box(d, (60, 640, W - 60, 940), GREENL, aw, r=22)
        paste(img, "people/listener_headphones.png", 1580, 660, 250, aw, flip=True)
        text(d, (110, 680), "Before:  “the decrease in the price of lanzel”", 34, RED, aw, True, bg=mix(GREENL, BG, aw))
        text(d, (110, 750), "After:     “the tariff reduction”", 34, GREEN, aw, True, bg=mix(GREENL, BG, aw))
        text(d, (110, 830), "The translator cannot repair a word it never received. LPV repaired the transcript first.",
             28, INK, aw, bg=mix(GREENL, BG, aw))
    cap = ("Listen: the speaker says “arancel” (tariff)" if t < 6.5 else
           "Whisper base hears “la lanzel”, a non-word" if t < 11.5 else
           "…and the translator turns it into nonsense" if t < 15 else
           "Propose: the language model and the term memory both suggest “arancel”" if t < 20.5 else
           "Verify: the CTC model searches the audio for each candidate" if t < 26.5 else
           "Score: the audio prefers the edit to the original, and to just deleting the words" if t < 31 else
           "Accepted: “la bajada de arancel”" if t < 33.5 else
           "Translate: the repaired term reaches the English output")
    caption(d, cap, a0)


def ex2(img, d, t, e, chosen):
    """CICAA: written in the record but never said"""
    a0 = ease(t, 0.0, 0.5)
    seg0, dur = 9.6, e["dur"]
    play = min(seg0 + t - 1.0, dur) if t > 1.0 else None
    step = 0 if t < 13 else 1 if t < 17.5 else 2 if t < 29 else 3
    header(d, 2, "A term in the record that was never said", step, a0)
    paste(img, "people/speaker_lectern.png", 60, 170, 230, a0)
    wv = Wave(e["audio"], e["sr"], 340, 160, 1840, 300, seg0, dur)
    wv.draw(d, a0, play if t < 29 else dur)
    ws = e["words"]
    n = len(ws)
    row(d, 320, "OFFICIAL RECORD (reference)", a0)
    karaoke(d, ws, 520, 350, play, 32, hl=None, lo=n - 8, hi=n)
    if play is None or play > ws[-1][1]:
        pass
    a1 = ease(t, 7.0)
    row(d, 410, "SAID", a1, 22)
    rich(d, 520, 440, [("…obligaciones de control impuestas por", None), ("ICCAT", "blue"),
                       ("(English acronym)", "grey")], 32, a1)
    a2 = ease(t, 9.5)
    row(d, 500, "WHISPER BASE WROTE" if t < 28 else "AFTER LPV", a2, 22)
    H = e["trace"]["H"]
    assert H.rstrip(".").endswith("impuestas por ICAD")
    if t < 28:
        rich(d, 520, 530, [("…obligaciones de control impuestas por", None), ("ICAD", "red")], 32, a2)
    else:
        aa = ease(t, 28)
        rich(d, 520, 530, [("…obligaciones de control impuestas por", None), ("ICAT", "green")], 32, aa)
    if 13 <= t < 18:
        ap = ease(t, 13) * (1 - ease(t, 17.5, 0.5))
        box(d, (60, 610, W - 60, 960), PEACHL, ap, r=22)
        paste(img, "arch/term_memory.png", 110, 640, 130, ap)
        text(d, (300, 655), "Term memory", 32, INK, ap, True, bg=mix(PEACHL, BG, ap))
        text(d, (300, 697), "other days' records write “CICAA”", 24, GREY, ap, bg=mix(PEACHL, BG, ap))
        paste(img, "arch/llm_proposer.png", 110, 800, 130, ap)
        text(d, (300, 815), "Language model", 32, INK, ap, True, bg=mix(PEACHL, BG, ap))
        text(d, (300, 857), "“ICAD” looks wrong", 24, GREY, ap, bg=mix(PEACHL, BG, ap))
        for i, (s, src) in enumerate((("CICAA", "memory"), ("ICCAT", "memory"), ("ICAT", "LLM"))):
            chip(d, 900, 670 + i * 90, s, src, ap * ease(t, 14 + i * 0.8))
    if t >= 17.5:
        av = ease(t, 17.5) * (1 - ease(t, 29.5, 0.5))
        box(d, (60, 610, W - 60, 960), TEALL, av, r=22)
        paste(img, "arch/verifier.png", 100, 640, 120, av)
        text(d, (100, 770), "Verifier", 30, INK, av, True, bg=mix(TEALL, BG, av))
        text(d, (100, 806), "listens again", 22, GREY, av, bg=mix(TEALL, BG, av))
        cc, ci, ct = cand(e, "CICAA"), cand(e, "ICCAT"), cand(e, "ICAT")
        dl, cm = chosen
        rows_ = [("CICAA", cc, f"s = {cc['cost']:.1f}: the frames do not read “CICAA” (floor {cm})", "no", 18.5),
                 ("ICCAT", ci, f"s = {ci['cost']:.1f} passes, but Δ = {ci['delta']:+.1f}: the sentence fits the audio worse",
                  "no", 21.0),
                 ("ICAT", ct, f"s = {ct['cost']:.1f}, Δ = {ct['delta']:+.1f}, Δdel = {ct['ddel']:+.1f}: all three tests pass",
                  "ok", 23.5)]
        for i, (s, cobj, why, st, t0) in enumerate(rows_):
            ar = ease(t, t0) * av
            x = chip(d, 380, 640 + i * 100, s, "", ar, st, 30)
            text(d, (x + 30, 652 + i * 100), why, 26, GREEN if st == "ok" else RED, ar, True, bg=mix(TEALL, BG, av))
            paste(img, "arch/accept.png" if st == "ok" else "arch/reject.png", 1760, 640 + i * 100, 56, ar)
        assert abs(cc["cost"]) > abs(cm) and ci["delta"] < dl and ct["delta"] > dl and ct["ddel"] > 0 and ct["cost"] > cm
    if t >= 29.5:
        aw = ease(t, 29.5)
        box(d, (60, 640, W - 60, 960), GREENL, aw, r=22)
        assert "imposed by ICAD" in e["mt"]["mt_none"] and "imposed by ICAT" in e["mt"]["mt_memllm"]
        text(d, (110, 670), "English before:  “…imposed by ICAD”     after LPV:  “…imposed by ICAT”", 32, INK, aw, True,
             bg=mix(GREENL, BG, aw))
        text(d, (110, 730), "LPV writes what the audio supports, not what the record says.", 30, GREEN, aw, True,
             bg=mix(GREENL, BG, aw))
        text(d, (110, 790), "Even Whisper large-v3, prompted with a glossary that holds “CICAA”, writes “ICAT” here. An exact-match",
             26, INK, aw, bg=mix(GREENL, BG, aw))
        text(d, (110, 828), "score still counts CICAA as lost; the audit labels it “unheard”: an edited record, not a recognition error.",
             26, INK, aw, bg=mix(GREENL, BG, aw))
    cap = ("Listen: the official record ends “…impuestas por la CICAA”" if t < 7 else
           "Listening check: “la CICAA” was not said; the speaker uses the English acronym ICCAT" if t < 9.5 else
           "Whisper base writes “ICAD”" if t < 13 else
           "Propose: the memory knows the record's spelling, the language model guesses" if t < 17.5 else
           "Verify: each candidate must be found in the audio and must improve the sentence" if t < 28 else
           "Accepted: “ICAT”, the closest form to what was said" if t < 29.5 else
           "The record's word is rejected because the audio never says it")
    caption(d, cap, a0)


def ex3(img, d, t, e, chosen):
    """pepinos -> pimientos: the unverified LLM breaks a correct word"""
    a0 = ease(t, 0.0, 0.5)
    dur = e["dur"]
    play = min(t - 1.0, dur) if t > 1.0 else None
    step = 0 if t < 8.5 else 1 if t < 12.5 else 2 if t < 20 else 3
    header(d, 3, "A language model “fixes” a correct word", step, a0)
    paste(img, "people/speaker_lectern.png", 60, 170, 230, a0)
    wv = Wave(e["audio"], e["sr"], 340, 160, 1840, 300)
    wv.draw(d, a0, play if t < 20 else dur)
    ws = e["words"]
    row(d, 320, "SAID", a0)
    karaoke(d, ws, 520, 350, play, 32, hl={"pepinos"} if t > 7 else None, lo=5)
    a1 = ease(t, 5.0)
    row(d, 410, "WHISPER BASE WROTE", a1, 22)
    H = e["trace"]["H"]
    assert "los pepinos españoles" in H
    rich(d, 520, 440, [("…las sospechas sobre los", None), ("pepinos", "green"), ("españoles no se han confirmado.", None),
                       ("✓ correct", "grey")], 32, a1)
    c = cand(e, "pimientos")
    if 8.5 <= t < 13:
        ap = ease(t, 8.5) * (1 - ease(t, 12.5, 0.5))
        box(d, (60, 610, W - 60, 960), PEACHL, ap, r=22)
        paste(img, "arch/llm_proposer.png", 110, 650, 130, ap)
        text(d, (300, 665), "Language model alone", 32, INK, ap, True, bg=mix(PEACHL, BG, ap))
        text(d, (300, 707), "rewrites a word it finds unlikely", 24, GREY, ap, bg=mix(PEACHL, BG, ap))
        ai = ap * ease(t, 9.5)
        rich(d, 900, 680, [("pepinos", "strike"), ("→", None), ("pimientos", "peach"), ("(cucumbers → peppers)", "grey")],
             34, ai, bg=PEACHL)
        aw = ap * ease(t, 10.8)
        assert "Spanish peppers" in e["mt"]["mt_llmblind"]
        text(d, (900, 790), "Unverified LLM correction, translated:", 26, GREY, aw, bg=mix(PEACHL, BG, ap))
        rich(d, 900, 830, [("“…suspicions about Spanish", None), ("peppers", "red"), ("…”", None)], 32, aw, bg=PEACHL)
    if t >= 12.5:
        av = ease(t, 12.5) * (1 - ease(t, 20, 0.5))
        box(d, (60, 610, W - 60, 960), TEALL, av, r=22)
        paste(img, "arch/verifier.png", 100, 640, 120, av)
        text(d, (100, 770), "Verifier", 30, INK, av, True, bg=mix(TEALL, BG, av))
        text(d, (100, 806), "listens again", 22, GREY, av, bg=mix(TEALL, BG, av))
        text(d, (380, 650), "The verifier scores the whole sentence with “pimientos” against the sentence with “pepinos”:",
             28, INK, ease(t, 13) * av, bg=mix(TEALL, BG, av))
        bar(d, 1100, 730, c["delta"], 8, ease(t, 14.5) * av, "Δ", "the audio clearly prefers “pepinos”")
        ar = ease(t, 16.5) * av
        paste(img, "arch/reject.png", 380, 840, 80, ar)
        text(d, (480, 858), "Edit rejected: the transcript keeps “pepinos”", 32, INK, ar, True, bg=mix(TEALL, BG, av))
        assert c["delta"] < chosen[0]
    if t >= 20:
        aw = ease(t, 20)
        box(d, (60, 640, W - 60, 960), GREENL, aw, r=22)
        paste(img, "people/listener_headphones.png", 1580, 660, 250, aw, flip=True)
        assert "Spanish cucumbers" in e["mt"]["mt_memllm"]
        text(d, (110, 680), "Unverified LLM:   “…suspicions about Spanish peppers…”", 34, RED, aw, True, bg=mix(GREENL, BG, aw))
        text(d, (110, 750), "LPV:                    “…suspicions about Spanish cucumbers…”", 34, GREEN, aw, True,
             bg=mix(GREENL, BG, aw))
        text(d, (110, 830), "The language model knows which words look odd, but not what was said. The audio does.",
             28, INK, aw, bg=mix(GREENL, BG, aw))
    cap = ("Listen: “…las sospechas sobre los pepinos españoles…” (Spanish cucumbers)" if t < 5 else
           "Whisper base gets it right" if t < 8.5 else
           "A language model on its own turns cucumbers into peppers" if t < 12.5 else
           "Verify: the audio decides" if t < 20 else
           "The correct word survives, and so does the translation")
    caption(d, cap, a0)


def scene_end(img, d, t, dur):
    a = ease(t, 0.2)
    text(d, (W / 2, 120), "What LPV does in the paper", 52, INK, a, True, anchor="mm")
    cards = [("24.6% → 16.9%", "domain terms lost by Whisper base", "Europarl-ST, memory of earlier days"),
             ("≤ 0.8%", "of the terms a recognizer had right", "are broken by an edit"),
             ("70.7% vs 6.9%", "of accepted vs rejected edits", "confirmed by Whisper large-v3")]
    for i, (big, l1, l2) in enumerate(cards):
        ai = ease(t, 0.6 + i * 0.6)
        x0 = 120 + i * 580
        box(d, (x0, 260, x0 + 520, 640), PANEL, ai, r=24, outline=(222, 226, 232))
        text(d, (x0 + 260, 380), big, 54, TEAL, ai, True, bg=PANEL, anchor="mm")
        text(d, (x0 + 260, 480), l1, 24, INK, ai, bg=PANEL, anchor="mm")
        text(d, (x0 + 260, 516), l2, 24, GREY, ai, bg=PANEL, anchor="mm")
    ae = ease(t, 2.6)
    text(d, (W / 2, 760), "No training. Any recognizer, any translator.", 40, INK, ae, True, anchor="mm")
    text(d, (W / 2, 830), "Guragain, Dahal, de Córdoba, D'Haro · Listen, Propose, Verify (CSL, submitted)", 26, GREY, ae,
         anchor="mm")


# ---------------------------------------------------------------------------------------------- timeline
def timeline(ex):
    return [("title", 5.0, None, 0), ("ex1", 41.0, "arancel", 1.0), ("ex2", 37.0, "cicaa", 1.0),
            ("ex3", 27.0, "pepinos", 1.0), ("end", 8.0, None, 0)]


def frame(t, ex, chosen, tl):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    t0 = 0.0
    for name, dur, key, _ in tl:
        if t < t0 + dur:
            lt = t - t0
            if name == "title":
                scene_title(img, d, lt, dur)
            elif name == "end":
                scene_end(img, d, lt, dur)
            else:
                {"ex1": ex1, "ex2": ex2, "ex3": ex3}[name](img, d, lt, ex[key], chosen)
                # fade out at the end of each example
                fo = ease(lt, dur - 0.6, 0.6)
                if fo > 0:
                    img = Image.blend(img, Image.new("RGB", (W, H), BG), fo)
            break
        t0 += dur
    return img


def audio_track(ex, tl):
    sr = 16000
    total = sum(x[1] for x in tl)
    out = np.zeros(int(total * sr) + sr, dtype=np.float32)
    t0 = 0.0
    for name, dur, key, off in tl:
        if key:
            a = ex[key]["audio"]
            if key == "cicaa":
                a = a[int(9.6 * sr):]
            a = a / (np.abs(a).max() + 1e-9) * 0.8
            s = int((t0 + off) * sr)
            out[s:s + len(a)] += a
        t0 += dur
    return out, sr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", type=float, nargs="*")
    a = ap.parse_args()
    ex, chosen = load()
    tl = timeline(ex)
    OUT.mkdir(exist_ok=True)
    if a.still:
        for s in a.still:
            frame(s, ex, chosen, tl).save(OUT.parent.parent / f"experiments/exp63_lpv/results/video_still_{s:05.1f}.png")
        return 0
    au, sr = audio_track(ex, tl)
    wavp = OUT / "_audio.wav"
    sf.write(str(wavp), au, sr)
    total = sum(x[1] for x in tl)
    mp4 = OUT / "lpv_explainer.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-i", str(wavp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                          "-crf", "20", "-preset", "medium", "-tune", "animation", "-c:a", "aac", "-b:a", "128k",
                          "-shortest", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    n = int(total * FPS)
    for i in range(n):
        p.stdin.write(frame(i / FPS, ex, chosen, tl).tobytes())
        if i % 300 == 0:
            print(f"{i}/{n}", flush=True)
    p.stdin.close()
    p.wait()
    wavp.unlink()
    print(mp4, mp4.stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
