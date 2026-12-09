"""PubMedQA (Jin et al., 2019): yes / no / maybe answers to biomedical research questions.

PQA-L has 1,000 expert-labelled questions, each from a PubMed abstract whose
title is a question; the abstract without its conclusion is the context.
A fixed-seed sample of 100 is used (free-tier limits).

Conditions (same LLM, temperature 0):
    closed-book   question only                           (LLM-only, B1)
    grounded      question + the abstract's context       (evidence-grounded generation;
                                                           the "reasoning-required" setting)
    medrac-kb     MedRAC-QA's own retrieval over MedQuAD: the evidence gate (gamma)
                  decides whether our consumer-health knowledge base can answer at all;
                  answered questions get the top-5 passages as context

The third condition measures a limit: MedQuAD is written for patients, and
PubMedQA asks about research findings, so retrieval is expected to find little.
Abstentions are counted, not scored.

Metrics: accuracy and macro-F1 over yes/no/maybe, McNemar on correctness
(grounded vs closed-book), and the abstention rate of medrac-kb.

    python experiments/eval_pubmedqa.py            (about 210 LLM calls)
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter

from common import RAW, save
from llm_memo import MemoLLM, experiment_client
from metrics import macro_f1, mcnemar, wilson

from medrac_qa.config import Settings, load_dotenv
from medrac_qa.embedder import MiniLMEmbedder
from medrac_qa.evidence import sufficiency
from medrac_qa.knowledge import KnowledgeBase
from medrac_qa.llm import LLMClient

SEED = 3
N = 100
LABELS = ["yes", "no", "maybe"]
SYSTEM = ("You answer biomedical research questions. Reply with exactly one word: yes, no, or maybe. "
          "Use 'maybe' only when the evidence is genuinely inconclusive.")


def parse(text: str) -> str:
    m = re.search(r"\b(yes|no|maybe)\b", (text or "").lower())
    return m.group(1) if m else "maybe"


def main() -> None:
    load_dotenv()
    s = Settings()
    data = json.loads((RAW / "ori_pqal.json").read_text(encoding="utf-8"))
    ids = sorted(data)
    random.Random(SEED).shuffle(ids)
    ids = ids[:N]
    llm = MemoLLM(experiment_client(s, 60, 20),
                  name="pubmedqa", min_interval_s=4.4)
    kb = KnowledgeBase.load(s.index_dir)
    enc = MiniLMEmbedder(s.model_dir)

    rows = []
    for i, pid in enumerate(ids, 1):
        d = data[pid]
        q, gold = d["QUESTION"], d["final_decision"]
        context = " ".join(d["CONTEXTS"])
        closed = parse(llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], 0.0).text)
        grounded = parse(llm.chat([{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"}], 0.0).text)
        hits = kb.search(enc.encode([q])[0], 5)
        enough, best = sufficiency(hits, s.evidence_threshold)
        kb_pred = None
        if enough:
            ctx = "\n\n".join(f"[{j}] {h.passage.text}" for j, h in enumerate(hits, 1))
            kb_pred = parse(llm.chat([{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}], 0.0).text)
        rows.append({"pmid": pid, "gold": gold, "closed": closed, "grounded": grounded,
                     "kb_best_score": round(best, 4), "kb_answered": enough, "kb": kb_pred})
        if i % 25 == 0:
            print(f"{i}/{N}  new calls={llm.new_calls}", flush=True)

    gold = [r["gold"] for r in rows]

    def score(pred):
        k = sum(p == g for p, g in zip(pred, gold))
        return {"accuracy": round(k / len(gold), 4), "ci95": wilson(k, len(gold)),
                "macro_f1": round(macro_f1(gold, pred, LABELS), 4), "predicted": dict(Counter(pred))}

    answered = [r for r in rows if r["kb_answered"]]
    out = {
        "n": len(rows), "gold": dict(Counter(gold)), "llm_model": s.llm_model,
        "closed_book": score([r["closed"] for r in rows]),
        "grounded": score([r["grounded"] for r in rows]),
        "grounded_vs_closed_mcnemar": mcnemar([r["grounded"] == r["gold"] for r in rows],
                                              [r["closed"] == r["gold"] for r in rows]),
        "medrac_kb": {
            "answered": len(answered), "abstained": len(rows) - len(answered),
            "abstain_rate": round(1 - len(answered) / len(rows), 4),
            "accuracy_on_answered": round(sum(r["kb"] == r["gold"] for r in answered) / len(answered), 4) if answered else None,
            "closed_book_accuracy_on_same": round(sum(r["closed"] == r["gold"] for r in answered) / len(answered), 4) if answered else None,
            "median_best_score": sorted(r["kb_best_score"] for r in rows)[len(rows) // 2],
        },
        "llm_calls_new": llm.new_calls,
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    print("saved", save("pubmedqa", out))


if __name__ == "__main__":
    main()
