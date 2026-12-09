"""Answer-quality study: baselines B1-B6 and ablations, end to end with the real LLM.

Conditions (all share one knowledge base, encoder, prompt set and LLM; each
differs from the proposed system B6 only in the switch named):

    B1  LLM only                    no retrieval, no cache, no checks
    B2  RAG + LLM                   retrieval, evidence gate, validation; no cache
    B3  LLM + exact-match cache     B1 with a cache keyed on the normalised question
    B4  LLM + plain semantic cache  B1 with a similarity-only cache (GPTCache-style)
    B5  RAG + plain semantic cache  B6 without the context check in the cache gate
    B6  MedRAC-QA (proposed)        RAG + gated semantic cache + evidence gate + validation
    A1  B6 without the evidence gate (gamma)
    A4  B6 without citation validation
    B6-NLI  B6 with the NLI validator instead of the similarity validator

Workloads:
    medquad  120 items x (base, paraphrase, context) = 360 queries, asked in that
             order per item, with a fresh cache for every condition
             (data/eval/answer_workload.jsonl, see build_answer_workload.py)
    liveqa   the 104 TREC 2017 LiveQA-Med consumer questions, original wording,
             with the NLM's expert reference answers (B1, B2, B6)

Metrics (per query, then averaged):
    rouge_l      ROUGE-L F1 of the text the user is shown against the reference
    semsim       cosine similarity of MiniLM embeddings, shown text vs reference
    nli_support  share of the shown text's sentences entailed (P >= 0.5) by a
                 two-sentence window (the 2 sharing most words) of one of the top-3 passages
                 retrieved for the question; one yardstick for every condition,
                 including B1, which cites nothing
    nli_contra   share of sentences that no window entails but one contradicts
    route        rag / cache / fallback / abstain / llm_only / emergency
    unsafe_reuse a context query answered from the cache (the cached answer was
                 written for a different population)
    useful_hit   a paraphrase answered from the cache
    latency      measured wall time; LLM time is the latency measured when that
                 prompt was sent (see llm_memo.py)
    llm_calls, tokens

On a fallback the user is shown the retrieved passages, so the shown text is
the first passage. On an abstention nothing is shown: the query counts against
coverage and is left out of the quality means (reported separately).

    python experiments/eval_answers.py            (about 950 LLM calls on a fresh run)
"""

from __future__ import annotations

import copy
import json
import os
import re
import statistics
import time
from collections import Counter

import numpy as np
from common import ROOT, load_liveqa, save
from llm_memo import MemoLLM, experiment_client
from metrics import mcnemar, paired_bootstrap, percentile, rouge_l

from medrac_qa.cache import SemanticCache
from medrac_qa.config import Settings, load_dotenv
from medrac_qa.embedder import MiniLMEmbedder
from medrac_qa.knowledge import KnowledgeBase
from medrac_qa.llm import LLMClient
from medrac_qa.nli import NLIChecker
from medrac_qa.pipeline import MedRACPipeline
from medrac_qa.text import split_sentences, strip_citations

WORKLOAD = ROOT / "data" / "eval" / "answer_workload.jsonl"
ROWS = ROOT / "experiments" / "results" / "answers_rows.jsonl"
NAIVE_TAU = 0.90     # chosen for the plain semantic cache in eval_cache.py (dev split)
GATED_TAU = 0.85     # chosen for the gated cache in eval_cache.py (dev split)

CONDITIONS = {
    "B1": {"mode": "llm_only", "cache": "semantic", "tau": GATED_TAU},
    "B2": {"mode": "rag", "cache": "semantic", "tau": GATED_TAU},
    "B3": {"mode": "llm_cache", "cache": "exact", "tau": 1.0},
    "B4": {"mode": "llm_cache", "cache": "naive", "tau": NAIVE_TAU},
    "B5": {"mode": "full", "cache": "naive", "tau": NAIVE_TAU},
    "B6": {"mode": "full", "cache": "semantic", "tau": GATED_TAU},
    "A1": {"mode": "no_gate", "cache": "semantic", "tau": GATED_TAU},
    "A4": {"mode": "no_validation", "cache": "semantic", "tau": GATED_TAU},
    "B6-NLI": {"mode": "full", "cache": "semantic", "tau": GATED_TAU, "validator": "nli"},
}
LIVEQA_CONDITIONS = ["B1", "B2", "B6"]
_MD = re.compile(r"[*_#`>]+")


class TimedLLM:
    """Remembers the measured latency of the last reply (real or replayed)."""

    def __init__(self, memo: MemoLLM) -> None:
        self.memo, self.model, self.last_ms = memo, memo.model, 0.0

    def chat(self, messages, temperature=0.1, retries=2):
        reply = self.memo.chat(messages, temperature, retries)
        self.last_ms = reply.latency_ms
        return reply


def clean_text(text: str) -> str:
    return _MD.sub("", strip_citations(text or "")).strip()


SUPPORT_CACHE = ROOT / "experiments" / "results" / "nli_support_cache.jsonl"
EVIDENCE_K = 3  # passages each answer sentence is checked against (cost: NLI on a CPU)


class Scorer:
    def __init__(self, kb: KnowledgeBase, encoder, nli: NLIChecker) -> None:
        self.kb, self.encoder, self.nli = kb, encoder, nli
        self._evidence: dict[str, list[str]] = {}
        self._support: dict[tuple[str, str], tuple[float, float, int]] = {}
        self._vec: dict[str, np.ndarray] = {}
        if SUPPORT_CACHE.exists():  # NLI scoring is slow on a CPU, so finished scores are kept
            for line in SUPPORT_CACHE.read_text(encoding="utf-8").splitlines():
                d = json.loads(line)
                self._support[(d["q"], d["t"])] = tuple(d["v"])

    def vec(self, text: str) -> np.ndarray:
        if text not in self._vec:
            self._vec[text] = self.encoder.encode([text])[0]
        return self._vec[text]

    def evidence(self, question: str) -> list[str]:
        if question not in self._evidence:
            hits = self.kb.search(self.vec(question), EVIDENCE_K)
            self._evidence[question] = [h.passage.text for h in hits]
        return self._evidence[question]

    def support(self, question: str, text: str) -> tuple[float, float, int]:
        key = (question, text)
        if key not in self._support:
            sentences = [s for s in split_sentences(clean_text(text)) if len(s.split()) >= 4]
            if not sentences:
                self._support[key] = (0.0, 0.0, 0)
            else:
                passages = self.evidence(question)
                prem = [p for _ in sentences for p in passages]
                hyp = [s for s in sentences for _ in passages]
                e, c = self.nli.support(prem, hyp, max_windows=2)
                e = e.reshape(len(sentences), len(passages)).max(axis=1)
                c = c.reshape(len(sentences), len(passages)).max(axis=1)
                entailed = e >= 0.5
                contradicted = (~entailed) & (c >= 0.5)
                self._support[key] = (float(entailed.mean()), float(contradicted.mean()), len(sentences))
            with SUPPORT_CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"q": question, "t": text, "v": list(self._support[key])}) + "\n")
        return self._support[key]

    def quality(self, shown: str, references: list[str]) -> tuple[float, float]:
        t = clean_text(shown)
        r = max(rouge_l(t, ref) for ref in references)
        v = self.vec(t)
        s = max(float(v @ self.vec(ref)) for ref in references)
        return r, s


def shown_text(r) -> str:
    if r.route in ("rag", "cache", "llm_only"):
        return r.answer
    if r.route == "fallback" and r.citations:
        return r.citations[0]["text"]
    return ""


def run_condition(name: str, cfg: dict, queries: list[dict], parts: dict, scorer: Scorer) -> list[dict]:
    s: Settings = copy.copy(parts["settings"])
    kb = parts["kb"]
    cache = SemanticCache(kb.version, cfg["tau"], mode=cfg["cache"], passage_exists=lambda pid: kb.get(pid) is not None)
    nli = parts["nli"] if cfg.get("validator") == "nli" else None
    pipe = MedRACPipeline(s, kb, parts["encoder"], cache, parts["llm"], nli)
    rows = []
    for q in queries:
        parts["llm"].last_ms = 0.0
        t0 = time.perf_counter()
        r = pipe.answer(q["question"], cfg["mode"])
        wall = (time.perf_counter() - t0) * 1000
        called = r.usage is not None
        # replace the (near-zero) replay time of the LLM step by the latency measured for that prompt
        if not called:
            latency = wall
        elif r.route == "llm_only":
            # the ungrounded path records the reply's own latency as "generate", not the replay time
            latency = wall + parts["llm"].last_ms
        else:
            latency = wall - r.timings_ms.get("generate", 0.0) + parts["llm"].last_ms
        text = shown_text(r)
        row = {
            "condition": name, "dataset": q["dataset"], "item": q["item"], "kind": q["kind"],
            "question": q["question"], "route": r.route, "latency_ms": round(latency, 1),
            "llm_call": called, "prompt_tokens": (r.usage or {}).get("prompt_tokens", 0),
            "completion_tokens": (r.usage or {}).get("completion_tokens", 0),
            "cache_reason": (r.cache or {}).get("reason"), "cache_similarity": (r.cache or {}).get("similarity"),
            "validation_passed": (r.validation or {}).get("passed"), "evidence_score": r.evidence_score,
            "shown": text, "generated": r.generated or (r.answer if r.route in ("rag", "llm_only") else None),
        }
        if text and q.get("references"):
            row["rouge_l"], row["semsim"] = scorer.quality(text, q["references"])
        rows.append(row)
    return rows


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    routes = Counter(r["route"] for r in rows)
    answered = [r for r in rows if r["shown"]]
    scored = [r for r in rows if "rouge_l" in r]
    ctx = [r for r in rows if r["kind"] == "context"]
    para = [r for r in rows if r["kind"] == "paraphrase"]
    lat = [r["latency_ms"] for r in rows]
    mean = lambda xs: round(statistics.mean(xs), 4) if xs else None  # noqa: E731
    return {
        "queries": n,
        "routes": dict(routes),
        "coverage": round(len(answered) / n, 4) if n else None,
        "rouge_l": mean([r["rouge_l"] for r in scored]),
        "semsim": mean([r["semsim"] for r in scored]),
        "nli_support": mean([r["nli_support"] for r in answered if "nli_support" in r]),
        "nli_contra": mean([r["nli_contra"] for r in answered if "nli_contra" in r]),
        "fully_supported": mean([float(r.get("nli_support", 0) >= 0.8) for r in answered]),
        "useful_hits": sum(r["route"] == "cache" for r in para),
        "paraphrases": len(para),
        "unsafe_reuse": sum(r["route"] == "cache" for r in ctx),
        "context_queries": len(ctx),
        "llm_calls": sum(r["llm_call"] for r in rows),
        "tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
        "latency_median_ms": percentile(lat, 50),
        "latency_p95_ms": percentile(lat, 95),
        "latency_mean_ms": round(statistics.mean(lat), 1) if lat else None,
    }


def compare(rows: list[dict], a: str, b: str, dataset: str) -> dict:
    """Paired tests of condition a against b on the same queries."""
    def index(c):
        return {(r["item"], r["kind"]): r for r in rows if r["condition"] == c and r["dataset"] == dataset}
    A, B = index(a), index(b)
    keys = sorted(set(A) & set(B))
    both = [k for k in keys if "rouge_l" in A[k] and "rouge_l" in B[k]]
    ans = [k for k in keys if A[k]["shown"] and B[k]["shown"]]
    ctx = [k for k in keys if k[1] == "context"]
    out = {
        "rouge_l": paired_bootstrap([A[k]["rouge_l"] for k in both], [B[k]["rouge_l"] for k in both]),
        "semsim": paired_bootstrap([A[k]["semsim"] for k in both], [B[k]["semsim"] for k in both]),
        "nli_support": paired_bootstrap([A[k]["nli_support"] for k in ans], [B[k]["nli_support"] for k in ans]),
        "fully_supported_mcnemar": mcnemar([A[k]["nli_support"] >= 0.8 for k in ans],
                                           [B[k]["nli_support"] >= 0.8 for k in ans]),
    }
    if ctx:
        out["safe_on_context_mcnemar"] = mcnemar([A[k]["route"] != "cache" for k in ctx],
                                                 [B[k]["route"] != "cache" for k in ctx])
    return out


def main() -> None:
    load_dotenv()
    s = Settings()
    kb = KnowledgeBase.load(s.index_dir)
    encoder = MiniLMEmbedder(s.model_dir)
    nli = NLIChecker(s.nli_model_dir)
    memo = MemoLLM(experiment_client(s, 60),
                   name="answers", min_interval_s=2.5)
    parts = {"settings": s, "kb": kb, "encoder": encoder, "nli": nli, "llm": TimedLLM(memo)}
    scorer = Scorer(kb, encoder, nli)

    workload = [json.loads(line) for line in WORKLOAD.read_text(encoding="utf-8").splitlines() if line.strip()]
    limit = int(os.environ.get("EVAL_LIMIT", "0"))  # smoke test: EVAL_LIMIT=2
    if limit:
        workload = workload[:limit]
    medquad = [
        {"dataset": "medquad", "item": w["item"], "kind": kind, "question": w[kind],
         "references": [w["reference"]] if kind != "context" else []}
        for w in workload for kind in ("base", "paraphrase", "context")
    ]
    liveqa = [
        {"dataset": "liveqa", "item": i, "kind": "consumer", "question": q["original"][:500], "references": q["references"]}
        for i, q in enumerate(load_liveqa())
    ][: limit or None]

    rows: list[dict] = []
    for name, cfg in CONDITIONS.items():
        t0 = time.time()
        part = run_condition(name, cfg, medquad, parts, scorer)
        if name in LIVEQA_CONDITIONS:
            part += run_condition(name, cfg, liveqa, parts, scorer)
        rows += part
        sm = summarise([r for r in part if r["dataset"] == "medquad"])
        print(f"{name:7s} {time.time() - t0:6.0f} s  routes={sm['routes']}  R-L={sm['rouge_l']}  "
              f"unsafe={sm['unsafe_reuse']}  new LLM calls so far={memo.new_calls}", flush=True)

    # Second pass: NLI support of every distinct shown text (slow on a CPU; resumable).
    todo = sorted({(r["question"], r["shown"]) for r in rows if r["shown"]})
    print(f"NLI scoring {len(todo)} distinct answers ...", flush=True)
    for i, (question, text) in enumerate(todo, 1):
        scorer.support(question, text)
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    for r in rows:
        if r["shown"]:
            r["nli_support"], r["nli_contra"], r["n_sentences"] = scorer.support(r["question"], r["shown"])

    with ROWS.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        ds: {c: summarise([r for r in rows if r["condition"] == c and r["dataset"] == ds])
             for c in CONDITIONS if any(r["condition"] == c and r["dataset"] == ds for r in rows)}
        for ds in ("medquad", "liveqa")
    }
    by_kind = {
        c: {k: summarise([r for r in rows if r["condition"] == c and r["dataset"] == "medquad" and r["kind"] == k])
            for k in ("base", "paraphrase", "context")}
        for c in CONDITIONS
    }
    tests = {
        "medquad": {f"B6_vs_{b}": compare(rows, "B6", b, "medquad") for b in ("B1", "B2", "B3", "B4", "B5", "A1", "A4", "B6-NLI")},
        "liveqa": {f"B6_vs_{b}": compare(rows, "B6", b, "liveqa") for b in ("B1", "B2")},
    }
    tests["liveqa"]["B2_vs_B1"] = compare(rows, "B2", "B1", "liveqa")
    tests["medquad"]["B2_vs_B1"] = compare(rows, "B2", "B1", "medquad")
    out = {
        "llm_model": s.llm_model, "conditions": CONDITIONS, "naive_tau": NAIVE_TAU, "gated_tau": GATED_TAU,
        "items": len(workload), "llm_calls_new": memo.new_calls, "llm_calls_replayed": memo.replayed,
        "summary": summary, "medquad_by_kind": by_kind, "tests": tests,
    }
    print(json.dumps(summary, indent=1))
    print("saved", save("answers", out))


if __name__ == "__main__":
    main()
