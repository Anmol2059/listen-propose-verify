"""Local listening app for the reference-audit check (stdlib only, no installs).

Each listener enters a name, then hears the 100 clips of rows.json one by one (own shuffled order, category hidden)
and answers: is the [word] spoken as written?  yes / no / different / unclear  (+ optional note).
Answers autosave to answers/<name>.json after every click; reloading resumes. Score with score.py.

    venv/bin/python experiments/exp62_reference_audit/listening/server.py [--port 8765]
Open the printed URL (it carries an access key). Listeners should answer independently (own headphones).
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
import secrets
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ANS = HERE / "answers"
NAME = {"epic": "EPIC", "europarlst_full": "Europarl-ST", "covost2_all": "CoVoST 2"}
ITEMS = json.loads((HERE / "rows.json").read_text())
def tidy(s: str) -> str:
    """EPIC transcription markup -> readable text: '~Ahhen </Ahern/>' (mispronounced, intended) -> intended form;
    pauses '(.)' '(..)' '(1.84)', '//', fillers '-ehm-', cut words 'u=', '((...))' brackets dropped"""
    s = html.unescape(s)
    s = re.sub(r"\(\d+(\.\d+)?\)|\(\.+\)|//|-\w+-|\b\w+=(?=\s)|\(\(|\)\)", " ", s)
    s = re.sub(r"~\S+\s*</([^/]*)/>", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


PUBLIC = [{"id": it["id"], "corpus": NAME[it["corpus"]], "shown": tidy(it["shown"]), "token": it["token"]}
          for it in ITEMS]
KEY = secrets.token_urlsafe(8)


def clean(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "", name.strip().lower())[:30]


class H(BaseHTTPRequestHandler):
    def _ok(self, body: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authed(self, q: dict) -> bool:
        if q.get("k", [""])[0] != KEY:
            self._ok(b"forbidden: open the URL printed by server.py", "text/plain", 403)
            return False
        return True

    def log_message(self, *a) -> None:  # quiet
        pass

    def do_GET(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if not self._authed(q):
            return
        if u.path in ("/", "/index.html"):
            self._ok((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif u.path == "/items":
            name = clean(q.get("name", [""])[0])
            order = PUBLIC[:]
            random.Random(f"listen-{name}").shuffle(order)  # own order per listener
            f = ANS / f"{name}.json"
            prev = json.loads(f.read_text()) if f.exists() else {}
            self._ok(json.dumps({"items": order, "answers": prev}).encode(), "application/json")
        elif u.path.startswith("/clip/"):
            cid = u.path.split("/")[-1]
            f = HERE / "clips" / f"{cid}.wav"
            if re.fullmatch(r"L\d{3}", cid) and f.exists():
                self._ok(f.read_bytes(), "audio/wav")
            else:
                self._ok(b"no clip", "text/plain", 404)
        else:
            self._ok(b"not found", "text/plain", 404)

    def do_POST(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if not self._authed(q) or u.path != "/answer":
            return
        d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        name = clean(d.get("name", ""))
        if not name or d.get("id") not in {it["id"] for it in ITEMS} or \
                d.get("label") not in ("yes", "no", "different", "unclear"):
            self._ok(b'{"ok":false}', "application/json", 400)
            return
        ANS.mkdir(exist_ok=True)
        f = ANS / f"{name}.json"
        prev = json.loads(f.read_text()) if f.exists() else {}
        prev[d["id"]] = {"label": d["label"], "note": str(d.get("note", ""))[:200], "plays": int(d.get("plays", 0))}
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(prev, ensure_ascii=False, indent=1))
        tmp.replace(f)
        self._ok(json.dumps({"ok": True, "n": len(prev)}).encode(), "application/json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    host = socket.gethostname()
    print(f"local:   http://localhost:{a.port}/?k={KEY}", flush=True)
    print(f"network: http://{host}:{a.port}/?k={KEY}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
