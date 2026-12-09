"""Knowledge-preloading CAG (Chan et al., 2025) compared with RAG, on a topic slice.

MedRAC-QA's cache reuses *answers*. The other meaning of cache-augmented
generation preloads the whole *knowledge* into the model's context once and
lets every question reuse that prefix, with no retrieval step. It only works
when the knowledge fits in the context window: all of MedQuAD (about 5 million
tokens) does not, so the comparison uses a slice.

Slice: 30 topics (fixed seed) from GHR, GARD, NIDDK and NINDS, each with at
least four single-passage answers. The knowledge pack is every passage of
those topics, numbered [1]..[M] (about 20-30 thousand tokens).

Questions: two MedQuAD questions per topic (60 in all); the
reference is the NIH answer.

Conditions (same LLM, same grounded instructions, same scoring):
    rag       MedRAC-QA retrieval: top-5 passages from the WHOLE knowledge base
    preload   the full topic pack in the system message (an identical prefix for
              every question, which lets the provider cache it), the question after it

Metrics: ROUGE-L and semantic similarity to the reference; share of answers
passing citation validation; latency; prompt tokens, and how many of them the
provider reports as served from its cache.

    python experiments/eval_cag_preload.py         (about 110 LLM calls)
"""

from __future__ import annotations

import random
import statistics

from common import save
from llm_memo import MemoLLM, experiment_client
from metrics import paired_bootstrap, percentile, rouge_l

from medrac_qa.config import Settings, load_dotenv
from medrac_qa.embedder import MiniLMEmbedder
from medrac_qa.evidence import validate_answer
from medrac_qa.knowledge import KnowledgeBase
from medrac_qa.llm import LLMClient
from medrac_qa.prompts import GROUNDED_SYSTEM, grounded_messages
from medrac_qa.text import strip_citations

SEED = 5
TOPICS = 30
PER_TOPIC = 2


def main() -> None:
    load_dotenv()
    s = Settings()
    kb = KnowledgeBase.load(s.index_dir)
    enc = MiniLMEmbedder(s.model_dir)
    llm = MemoLLM(experiment_client(s, 90),
                  name="cag_preload", min_interval_s=6.0)

    by_focus: dict[str, list] = {}
    for p in kb.passages:
        if p.source in ("GHR", "GARD", "NIDDK", "NINDS"):
            by_focus.setdefault(p.focus, []).append(p)
    chunk_count: dict[str, int] = {}
    for p in kb.passages:
        chunk_count[p.answer_id] = chunk_count.get(p.answer_id, 0) + 1
    eligible = sorted(f for f, ps in by_focus.items()
                      if len({p.answer_id for p in ps if chunk_count[p.answer_id] == 1}) >= 4 and len(ps) <= 14)
    rng = random.Random(SEED)
    topics = rng.sample(eligible, TOPICS)

    pack = [p for f in topics for p in by_focus[f]]
    pack_rows = {p.id: i for i, p in enumerate(kb.passages)}
    pack_vecs = kb.matrix[[pack_rows[p.id] for p in pack]]
    evidence = "\n\n".join(f"[{i}] ({p.source}: {p.focus})\n{p.text}" for i, p in enumerate(pack, 1))
    system = GROUNDED_SYSTEM + "\nEvidence passages:\n\n" + evidence
    pack_words = sum(len(p.text.split()) for p in pack)

    questions = []
    for f in topics:
        singles = [p for p in by_focus[f] if chunk_count[p.answer_id] == 1]
        for p in singles[:PER_TOPIC]:
            questions.append({"question": p.question.replace(" ?", "?"), "reference": p.text, "focus": f})

    rows = []
    for q in questions:
        hits = kb.search(enc.encode([q["question"]])[0], s.top_k)
        cites = [{"source": h.passage.source, "focus": h.passage.focus, "text": h.passage.text} for h in hits]
        r1 = llm.chat(grounded_messages(q["question"], cites))
        v1 = validate_answer(r1.text, [h.passage.text for h in hits], kb.vectors(hits), enc,
                             s.support_threshold, s.max_unsupported_rate)
        r2 = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": f"Question: {q['question']}"}])
        v2 = validate_answer(r2.text, [p.text for p in pack], pack_vecs, enc, s.support_threshold, s.max_unsupported_rate)
        for name, r, v in (("rag", r1, v1), ("preload", r2, v2)):
            text = strip_citations(r.text)
            rows.append({
                "condition": name, "question": q["question"], "focus": q["focus"],
                "rouge_l": rouge_l(text, q["reference"]),
                "semsim": float(enc.encode([text])[0] @ enc.encode([q["reference"]])[0]) if text else 0.0,
                "valid": v.passed, "latency_ms": r.latency_ms,
                "prompt_tokens": r.prompt_tokens, "cached_tokens": r.cached_tokens,
                "insufficient": "INSUFFICIENT_EVIDENCE" in r.text,
            })
        print(f"{len(rows) // 2}/{len(questions)}  new calls={llm.new_calls}", flush=True)

    def summary(cond: str) -> dict:
        rs = [r for r in rows if r["condition"] == cond]
        return {
            "n": len(rs),
            "rouge_l": round(statistics.mean(r["rouge_l"] for r in rs), 4),
            "semsim": round(statistics.mean(r["semsim"] for r in rs), 4),
            "validation_pass": round(sum(r["valid"] for r in rs) / len(rs), 4),
            "insufficient": sum(r["insufficient"] for r in rs),
            "latency_median_ms": percentile([r["latency_ms"] for r in rs], 50),
            "latency_p95_ms": percentile([r["latency_ms"] for r in rs], 95),
            "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for r in rs)),
            "cached_tokens_mean": round(statistics.mean(r["cached_tokens"] for r in rs)),
            "share_of_prompt_cached": round(sum(r["cached_tokens"] for r in rs) / max(1, sum(r["prompt_tokens"] for r in rs)), 4),
        }

    rag = [r for r in rows if r["condition"] == "rag"]
    pre = [r for r in rows if r["condition"] == "preload"]
    out = {
        "topics": topics, "pack_passages": len(pack), "pack_words": pack_words, "questions": len(questions),
        "rag": summary("rag"), "preload": summary("preload"),
        "preload_vs_rag": {
            "rouge_l": paired_bootstrap([r["rouge_l"] for r in pre], [r["rouge_l"] for r in rag]),
            "semsim": paired_bootstrap([r["semsim"] for r in pre], [r["semsim"] for r in rag]),
            "latency_ms": paired_bootstrap([r["latency_ms"] for r in pre], [r["latency_ms"] for r in rag]),
        },
        "full_kb_words": sum(len(p.text.split()) for p in kb.passages),
        "rows": rows,
    }
    print({k: v for k, v in out.items() if k not in ("rows", "topics")})
    print("saved", save("cag_preload", out))


if __name__ == "__main__":
    main()
