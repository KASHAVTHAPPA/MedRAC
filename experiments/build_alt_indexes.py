"""Embed the knowledge base with the other encoders compared in A7.

The passages and the text that is embedded ("question + chunk") are exactly
those of the deployed index; only the encoder changes. Output goes to
data/alt_index/<name>.npy (git-ignored). Slow on a CPU (about 20-80 minutes
per model), so finished parts are saved and a rerun resumes.

    python experiments/build_alt_indexes.py bge-small medembed-small pubmedbert
"""

from __future__ import annotations

import gzip
import json
import sys
import time

import numpy as np
from common import ROOT
from encoders import load_encoder

OUT = ROOT / "data" / "alt_index"
PART = 1024


def main(names: list[str]) -> None:
    with gzip.open(ROOT / "data" / "index" / "passages.json.gz", "rt", encoding="utf-8") as f:
        passages = json.load(f)
    texts = [f"{p['question']} {p['text']}" for p in passages]
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        final = OUT / f"{name}.npy"
        if final.exists():
            print(name, "exists")
            continue
        enc = load_encoder(name)
        parts_dir = OUT / f"{name}_parts"
        parts_dir.mkdir(exist_ok=True)
        t0 = time.time()
        for start in range(0, len(texts), PART):
            part = parts_dir / f"{start:06d}.npy"
            if not part.exists():
                np.save(part, enc.encode(texts[start : start + PART], batch_size=32).astype(np.float16))
            done = min(start + PART, len(texts))
            print(f"{name}: {done}/{len(texts)}  {time.time() - t0:.0f} s", flush=True)
        matrix = np.vstack([np.load(p) for p in sorted(parts_dir.glob("*.npy"))])
        assert matrix.shape[0] == len(texts)
        np.save(final, matrix)
        for p in parts_dir.glob("*.npy"):
            p.unlink()
        parts_dir.rmdir()
        print(name, "done", matrix.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
