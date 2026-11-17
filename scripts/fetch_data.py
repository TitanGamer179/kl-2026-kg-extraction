"""Download the CoNLL04 splits (SpERT preprocessing) into data/raw/."""
import sys
from pathlib import Path

import requests

BASE = "http://lavis.cs.hs-rm.de/storage/spert/public/datasets/conll04/"
FILES = ["conll04_train.json", "conll04_dev.json", "conll04_test.json", "conll04_types.json"]
out = Path(__file__).resolve().parents[1] / "data" / "raw"
out.mkdir(parents=True, exist_ok=True)
for f in FILES:
    r = requests.get(BASE + f, timeout=60)
    if r.status_code != 200:
        sys.exit(f"failed to download {f}: HTTP {r.status_code}")
    (out / f).write_bytes(r.content)
    print("ok", f, len(r.content))
