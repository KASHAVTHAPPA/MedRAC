"""Claim-checking study: the similarity validator vs the NLI validator.

A controlled test with known answers. From 250 MedQuAD passages (fixed seed)
one factual sentence is taken, and four claims are checked against the
passage it came from:

    supported   the sentence itself                         -> should be ACCEPTED
    negated     the sentence with its verb negated           -> should be REJECTED
                ("is" -> "is not", "can" -> "cannot", ...)
    swapped     the sentence with the topic name replaced    -> should be REJECTED
                by another disease from the knowledge base
    unrelated   a sentence from a passage about another      -> should be REJECTED
                topic, with the same question type

The two validators are exactly those of evidence.py:
    similarity  cosine(sentence, passage) >= 0.40  OR  word overlap >= 0.8
    nli         a two-sentence window entails it (P >= 0.5) OR word overlap >= 0.8,
                and it is not contradicted (no window entails, one contradicts)

Reported: acceptance rate per claim type, balanced accuracy over
supported vs all perturbed claims, and time per claim.

    python experiments/eval_nli.py
"""

from __future__ import annotations

import random
import re
import time

import numpy as np
from common import save

from medrac_qa.config import Settings
from medrac_qa.embedder import MiniLMEmbedder
from medrac_qa.evidence import LEXICAL_MIN, NLI_MIN, lexical_support
from medrac_qa.knowledge import KnowledgeBase
from medrac_qa.nli import NLIChecker
from medrac_qa.text import split_sentences

SEED = 11
N = 250
DELTA = 0.40
NEGATIONS = [(r"\bis\b", "is not"), (r"\bare\b", "are not"), (r"\bcan\b", "cannot"), (r"\bmay\b", "may not"),
             (r"\bcauses\b", "does not cause"), (r"\bhas\b", "does not have"), (r"\bhave\b", "do not have"),
             (r"\bwill\b", "will not"), (r"\bshould\b", "should not")]


def negate(sentence: str) -> str | None:
    if re.search(r"\b(not|no|never|cannot)\b", sentence, re.I):
        return None
    for pattern, repl in NEGATIONS:
        if re.search(pattern, sentence):
            return re.sub(pattern, repl, sentence, count=1)
    return None


def main() -> None:
    s = Settings()
    kb = KnowledgeBase.load(s.index_dir)
    enc = MiniLMEmbedder(s.model_dir)
    nli = NLIChecker(s.nli_model_dir)
    rng = random.Random(SEED)

    by_qtype: dict[str, list] = {}
    for p in kb.passages:
        by_qtype.setdefault(p.qtype, []).append(p)
    foci = sorted({p.focus for p in kb.passages if 1 <= len(p.focus.split()) <= 3})

    cases = []
    pool = kb.passages[:]
    rng.shuffle(pool)
    for p in pool:
        if len(cases) >= N:
            break
        sents = [x for x in split_sentences(p.text) if 8 <= len(x.split()) <= 40 and p.focus.lower() in x.lower()]
        neg = [(x, negate(x)) for x in sents if negate(x)]
        if not neg:
            continue
        sentence, negated = neg[0]
        other = rng.choice([f for f in foci if f.lower() != p.focus.lower()])
        swapped = re.sub(re.escape(p.focus), other, sentence, flags=re.I)
        far = [q for q in by_qtype[p.qtype] if q.focus != p.focus]
        donor = rng.choice(far)
        unrelated = next((x for x in split_sentences(donor.text) if len(x.split()) >= 8), None)
        if not unrelated:
            continue
        cases.append({"passage": p.text, "focus": p.focus, "supported": sentence, "negated": negated,
                      "swapped": swapped, "unrelated": unrelated})

    kinds = ["supported", "negated", "swapped", "unrelated"]
    passages = [c["passage"] for c in cases for _ in kinds]
    claims = [c[k] for c in cases for k in kinds]

    t0 = time.perf_counter()
    pv = enc.encode(passages)
    cv = enc.encode(claims)
    lex = np.array([lexical_support(c, p) for c, p in zip(claims, passages)])
    sim_ok = ((pv * cv).sum(axis=1) >= DELTA) | (lex >= LEXICAL_MIN)
    t_sim = (time.perf_counter() - t0) * 1000 / len(claims)

    t0 = time.perf_counter()
    ent, con = nli.support(passages, claims)
    contradicted = (ent < NLI_MIN) & (con >= NLI_MIN)
    nli_ok = ~contradicted & ((ent >= NLI_MIN) | (lex >= LEXICAL_MIN))
    t_nli = (time.perf_counter() - t0) * 1000 / len(claims)

    def report(ok: np.ndarray) -> dict:
        m = ok.reshape(len(cases), len(kinds))
        acc = {k: round(float(m[:, i].mean()), 3) for i, k in enumerate(kinds)}
        tpr = m[:, 0].mean()
        tnr = (~m[:, 1:]).mean()
        return {"accept_rate": acc, "balanced_accuracy": round(float((tpr + tnr) / 2), 3)}

    out = {
        "cases": len(cases),
        "similarity": {**report(sim_ok), "ms_per_claim": round(t_sim, 2)},
        "nli": {**report(nli_ok), "ms_per_claim": round(t_nli, 2)},
        "examples": cases[:5],
    }
    print({k: v for k, v in out.items() if k != "examples"})
    print("saved", save("nli_validator", out))


if __name__ == "__main__":
    main()
