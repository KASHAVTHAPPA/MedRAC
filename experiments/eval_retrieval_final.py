"""Final retrieval study: keyword vs dense vs hybrid (A5), encoders (A7), depth k (A8).

Query sets
    liveqa-original  38 real consumer questions (TREC 2017 LiveQA-Med) whose expert-judged
                     relevant answers (grade >= 3) are in the knowledge base; raw wording
    liveqa-summary   the same 38, as the NLM's one-line summary
    medquad-para     the 120 LLM-written paraphrases of the answer-study workload; the
                     relevant answer is the MedQuAD answer the question was written from

Retrievers
    bm25             keyword ranking only (lexical.py)
    dense:<enc>      cosine search with encoder <enc>
    hybrid:<enc>     dense:<enc> and bm25 fused with Reciprocal Rank Fusion (k = 60)
    rerank:minilm    the top 20 of dense:minilm re-ordered by a cross-encoder
                     (ms-marco-MiniLM-L-6-v2, ablation A6; medrac_qa/rerank.py)

Encoders (A7): minilm (deployed), bge-small, medembed-small (a medical fine-tune of
bge-small) and pubmedbert, each over the same 27,470 passages
(experiments/build_alt_indexes.py). An encoder whose index is not built yet is skipped.

Metrics: Hit@k for k = 1, 3, 5, 8, 10 (A8: how deep must we retrieve?), Recall@10,
MRR@10, and median query time (embedding + search). Ranks count distinct answers, so
two chunks of one answer do not fill two slots. Paired bootstrap on per-question
reciprocal rank: hybrid:minilm vs dense:minilm, and each encoder vs minilm.

    python experiments/eval_retrieval_final.py
"""

from __future__ import annotations

import json
import time

import numpy as np
from common import ROOT, load_liveqa, load_liveqa_qrels, save
from encoders import SPECS, load_encoder
from metrics import paired_bootstrap

from medrac_qa.config import Settings
from medrac_qa.knowledge import KnowledgeBase
from medrac_qa.lexical import BM25Index, rrf
from medrac_qa.rerank import CrossEncoderReranker

KS = (1, 3, 5, 8, 10)
DEPTH = 50


def distinct_answers(kb: KnowledgeBase, rows: list[int]) -> list[str]:
    seen: list[str] = []
    for i in rows:
        a = kb.passages[i].answer_id
        if a not in seen:
            seen.append(a)
    return seen[:10]


def top_rows(scores: np.ndarray, k: int) -> list[int]:
    idx = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in idx[np.argsort(-scores[idx])]]


def evaluate(kb, rank_fn, queries) -> tuple[dict, list[float]]:
    hits = {k: [] for k in KS}
    recall10, rr, lat = [], [], []
    for text, rel in queries:
        t0 = time.perf_counter()
        ranked = distinct_answers(kb, rank_fn(text))
        lat.append((time.perf_counter() - t0) * 1000)
        for k in KS:
            hits[k].append(bool(rel & set(ranked[:k])))
        recall10.append(len(rel & set(ranked)) / len(rel))
        rank = next((i for i, a in enumerate(ranked, 1) if a in rel), None)
        rr.append(1 / rank if rank else 0.0)
    out = {f"hit@{k}": round(float(np.mean(hits[k])), 3) for k in KS}
    out.update({"recall@10": round(float(np.mean(recall10)), 3), "mrr@10": round(float(np.mean(rr)), 3),
                "median_ms": round(float(np.median(lat)), 1), "n": len(queries)})
    return out, rr


def main() -> None:
    s = Settings()
    kb = KnowledgeBase.load(s.index_dir)
    bm25_path = s.index_dir / "bm25.npz"
    t0 = time.time()
    if bm25_path.exists():
        bm25 = BM25Index.load(bm25_path)
    else:
        bm25 = BM25Index([f"{p.question} {p.text}" for p in kb.passages])
        bm25.save(bm25_path)
    print(f"BM25 index ready ({time.time() - t0:.0f} s, {len(bm25.vocab)} terms)")

    # ---- query sets
    in_kb = {p.answer_id for p in kb.passages}
    aliases = json.loads((ROOT / "data" / "index" / "answer_aliases.json").read_text())
    relevant = {}
    for qid, answers in load_liveqa_qrels().items():
        reachable = {aliases.get(a, a) for a in answers} & in_kb
        if reachable:
            relevant[qid] = reachable
    live = [q for q in load_liveqa() if q["qid"] in relevant]
    workload = [json.loads(x) for x in (ROOT / "data" / "eval" / "answer_workload.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    sets = {
        "liveqa-original": [(q["original"][:1000], relevant[q["qid"]]) for q in live],
        "liveqa-summary": [(q["summary"], relevant[q["qid"]]) for q in live],
        "medquad-para": [(w["paraphrase"], {w["answer_id"]}) for w in workload],
    }

    # ---- retrievers
    encoders, matrices = {}, {}
    for name in SPECS:
        path = s.index_dir / "embeddings.npy" if name == "minilm" else ROOT / "data" / "alt_index" / f"{name}.npy"
        if not path.exists():
            print(f"skip {name}: index not built")
            continue
        encoders[name] = load_encoder(name)
        matrices[name] = np.load(path).astype(np.float32)

    def dense(name):
        enc, m = encoders[name], matrices[name]
        return lambda text: top_rows(m @ enc.encode_queries([text])[0], DEPTH)

    def hybrid(name):
        d = dense(name)
        return lambda text: rrf([d(text), bm25.top(text, DEPTH)])

    retrievers = {"bm25": lambda text: bm25.top(text, DEPTH)}
    for name in encoders:
        retrievers[f"dense:{name}"] = dense(name)
        retrievers[f"hybrid:{name}"] = hybrid(name)
    rr_dir = ROOT / "models" / "extra" / "reranker"
    if rr_dir.exists():
        reranker = CrossEncoderReranker(rr_dir)
        base = dense("minilm")

        def rerank(text):
            cand = base(text)[:20]
            texts = [f"{kb.passages[i].question} {kb.passages[i].text}" for i in cand]
            return reranker.rerank(text, cand, texts) + base(text)[20:]
        retrievers["rerank:minilm"] = rerank

    results, rr = {}, {}
    for set_name, queries in sets.items():
        results[set_name] = {}
        for r_name, fn in retrievers.items():
            res, rr[(set_name, r_name)] = evaluate(kb, fn, queries)
            results[set_name][r_name] = res
            print(f"{set_name:16s} {r_name:22s} hit@1={res['hit@1']:.3f} hit@5={res['hit@5']:.3f} "
                  f"hit@10={res['hit@10']:.3f} mrr={res['mrr@10']:.3f} {res['median_ms']} ms", flush=True)

    tests = {}
    for set_name in sets:
        base = rr[(set_name, "dense:minilm")]
        tests[set_name] = {
            r_name: paired_bootstrap(rr[(set_name, r_name)], base)
            for r_name in retrievers if r_name != "dense:minilm"
        }
    out = {
        "knowledge_base": {"passages": len(kb), "version": kb.version},
        "encoders": {n: SPECS[n][0] for n in encoders},
        "query_sets": {k: len(v) for k, v in sets.items()},
        "results": results,
        "tests_mrr_vs_dense_minilm": tests,
    }
    print("saved", save("retrieval_final", out))


if __name__ == "__main__":
    main()
