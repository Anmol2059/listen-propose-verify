"""Download all 8 CoVoST 2 es->en test shards (fixie-ai/covost2) and write
data/covost2_all/{manifest.jsonl, audio/*.mp3} for the WHOLE test split."""
import json, shutil
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
REPO = Path(__file__).resolve().parents[2]
D = REPO / "datasets/covost2_es_en/es_en"
OUT = REPO / "data/covost2_all"
(OUT / "audio").mkdir(parents=True, exist_ok=True)
n = 0
with (OUT / "manifest.jsonl").open("w") as fm:
    for i in range(8):
        f = D / f"test-{i:05d}-of-00008.parquet"
        if not f.exists():
            p = hf_hub_download("fixie-ai/covost2", f"es_en/{f.name}", repo_type="dataset",
                                local_dir=str(REPO / "datasets/covost2_es_en"))
            print("downloaded", p, flush=True)
        t = pq.read_table(f).to_pylist()
        for r in t:
            a = OUT / "audio" / f"{r['id']}.mp3"
            if not a.exists():
                a.write_bytes(r["audio"]["bytes"])
            fm.write(json.dumps({"id": r["id"], "client_id": r["client_id"], "audio_path": str(a.relative_to(REPO)),
                                 "sentence_es": r["sentence"], "translation_en": r["translation"], "shard": i}, ensure_ascii=False) + "\n")
            n += 1
        print(f"shard {i}: {len(t)} rows, total {n}", flush=True)
print("TOTAL", n)
