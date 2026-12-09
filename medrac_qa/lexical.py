"""BM25 keyword search and hybrid (keyword + embedding) retrieval.

Dense retrieval matches meaning but can miss rare exact terms: a drug name, a
gene symbol or an uncommon disease that the small encoder has hardly seen.
BM25 is the classic keyword ranking function of search engines (Robertson and
Zaragoza, 2009). For a query Q and passage D:

    score(D, Q) = sum over terms t in Q of
                  idf(t) * tf(t,D) * (k1 + 1) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))

Hybrid retrieval merges the two ranked lists with Reciprocal Rank Fusion
(Cormack et al., 2009): each passage scores sum 1 / (60 + rank) over the lists
it appears in. RRF needs no score normalisation, which matters because cosine
similarities and BM25 scores live on unrelated scales.

The index is a plain inverted file in NumPy arrays (term -> passages, counts),
built in a few seconds from the passage texts; no extra dependency is needed.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .query_analysis import STOPWORDS, _stem

_WORD = re.compile(r"[a-z0-9]+")
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS and len(w) > 1]


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        if texts is None:  # filled in by load()
            return
        self.n = len(texts)
        vocab: dict[str, int] = {}
        rows, cols, counts = [], [], []
        lengths = np.zeros(self.n, dtype=np.float32)
        for doc, text in enumerate(texts):
            tf = Counter(tokenize(text))
            lengths[doc] = sum(tf.values())
            for term, c in tf.items():
                rows.append(vocab.setdefault(term, len(vocab)))
                cols.append(doc)
                counts.append(c)
        self.vocab = vocab
        order = np.argsort(np.array(rows, dtype=np.int64), kind="stable")
        term_of = np.array(rows, dtype=np.int64)[order]
        self.docs = np.array(cols, dtype=np.int32)[order]
        self.tfs = np.array(counts, dtype=np.float32)[order]
        self.offsets = np.searchsorted(term_of, np.arange(len(vocab) + 1))
        df = np.diff(self.offsets).astype(np.float64)
        self.idf = np.log(1 + (self.n - df + 0.5) / (df + 0.5)).astype(np.float32)
        avgdl = float(lengths.mean()) if self.n else 1.0
        self.norm = (k1 * (1 - b + b * lengths / max(avgdl, 1e-9))).astype(np.float32)

    def save(self, path: Path) -> None:
        """Building takes about a minute for 27k passages, so the index is stored."""
        np.savez_compressed(path, docs=self.docs, tfs=self.tfs, offsets=self.offsets, idf=self.idf,
                            norm=self.norm, params=np.array([self.k1, self.b, self.n]))
        path.with_suffix(".vocab.json").write_text(json.dumps(list(self.vocab)), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        z = np.load(path)
        idx = cls(None)  # type: ignore[arg-type]
        idx.docs, idx.tfs, idx.offsets, idx.idf, idx.norm = z["docs"], z["tfs"], z["offsets"], z["idf"], z["norm"]
        idx.k1, idx.b, n = (float(x) for x in z["params"])
        idx.n = int(n)
        terms = json.loads(path.with_suffix(".vocab.json").read_text(encoding="utf-8"))
        idx.vocab = {t: i for i, t in enumerate(terms)}
        return idx

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        for term in set(tokenize(query)):
            t = self.vocab.get(term)
            if t is None:
                continue
            lo, hi = self.offsets[t], self.offsets[t + 1]
            docs, tf = self.docs[lo:hi], self.tfs[lo:hi]
            out[docs] += self.idf[t] * tf * (self.k1 + 1) / (tf + self.norm[docs])
        return out

    def top(self, query: str, k: int) -> list[int]:
        s = self.scores(query)
        k = min(k, self.n)
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx])]
        return [int(i) for i in idx if s[i] > 0]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal Rank Fusion of several ranked lists of passage rows."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))


__all__ = ["BM25Index", "rrf", "tokenize", "RRF_K"]
