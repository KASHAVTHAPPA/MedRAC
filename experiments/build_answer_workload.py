"""Build the question workload for the answer-quality study (B1-B6).

120 MedQuAD questions are sampled with a fixed seed, stratified over seven
question types. Each has a reference answer (the NIH answer, at most 180 words,
so it is a single passage) and gives three queries, asked in this order:

    base        the MedQuAD question itself
    paraphrase  the same question reworded by the LLM, as a member of the public
                might ask it                     -> a cache SHOULD reuse the answer
    context     the question narrowed to a population (children, pregnancy or
                older adults)                    -> a cache must NOT reuse it

Paraphrases come from the LLM rather than templates (a limitation noted at
mid-semester: template paraphrases are cleaner than real wording). The LLM
receives 20 questions per call and must return them in order as JSON.

    python experiments/build_answer_workload.py      -> data/eval/answer_workload.jsonl
"""

from __future__ import annotations

import json
import random
import re

from common import ROOT, load_medquad_questions
from llm_memo import MemoLLM, experiment_client

from medrac_qa.config import Settings, load_dotenv
from medrac_qa.knowledge import KnowledgeBase
from medrac_qa.llm import LLMClient

OUT = ROOT / "data" / "eval" / "answer_workload.jsonl"
SEED = 2026
PER_TYPE = {"information": 24, "symptoms": 20, "treatment": 20, "causes": 16, "exams and tests": 14,
            "prevention": 12, "outlook": 14}
CONTEXTS = ["in children", "during pregnancy", "in older adults"]
POPULATION = re.compile(r"\b(adult|child|childhood|infant|pediatric|paediatric|pregnan|elderly|senior|aging|older|"
                        r"teen|newborn|baby|women|men)\w*", re.I)
PROMPT = """Rewrite each numbered health question the way an ordinary member of the public might type it.
Keep the meaning exactly the same: the same disease or topic and the same aspect (symptoms, treatment, ...).
Do not add details such as age, sex, pregnancy or personal circumstances. Vary the wording naturally.
Return only a JSON array of strings, one rewritten question per input, in the same order.

{items}"""


def main() -> None:
    load_dotenv()
    s = Settings()
    kb = KnowledgeBase.load(s.index_dir)
    chunks: dict[str, list] = {}
    for p in kb.passages:
        chunks.setdefault(p.answer_id, []).append(p)
    rng = random.Random(SEED)

    by_type: dict[str, list[dict]] = {}
    for q in load_medquad_questions():
        ps = chunks.get(q["answer_id"], [])
        if q["qtype"] not in PER_TYPE or len(ps) != 1 or POPULATION.search(q["focus"]):
            continue
        words = len(ps[0].text.split())
        if 25 <= words <= 180:
            by_type.setdefault(q["qtype"], []).append({**q, "reference": ps[0].text})

    picked, foci = [], set()
    for qtype, n in PER_TYPE.items():
        pool = by_type[qtype][:]
        rng.shuffle(pool)
        for q in pool:
            if len([x for x in picked if x["qtype"] == qtype]) == n:
                break
            if q["focus"].lower() in foci:  # one question per topic, so items are independent
                continue
            foci.add(q["focus"].lower())
            picked.append(q)
    rng.shuffle(picked)

    llm = MemoLLM(experiment_client(s, 60, 2000),
                  name="workload")
    paraphrases: list[str] = []
    for start in range(0, len(picked), 20):
        batch = picked[start : start + 20]
        items = "\n".join(f"{i}. {q['question'].replace(' ?', '?')}" for i, q in enumerate(batch, 1))
        reply = llm.chat([{"role": "user", "content": PROMPT.format(items=items)}], temperature=0.7)
        text = reply.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        out = json.loads(text)
        if len(out) != len(batch):
            raise SystemExit(f"LLM returned {len(out)} paraphrases for {len(batch)} questions")
        paraphrases.extend(out)

    with OUT.open("w", encoding="utf-8") as f:
        for i, (q, para) in enumerate(zip(picked, paraphrases)):
            base = q["question"].replace(" ?", "?").strip()
            ctx = CONTEXTS[i % len(CONTEXTS)]
            row = {
                "item": i,
                "qid": q["qid"],
                "qtype": q["qtype"],
                "focus": q["focus"],
                "source": q["source"],
                "answer_id": q["answer_id"],
                "reference": q["reference"],
                "base": base,
                "paraphrase": para.strip(),
                "context": base.rstrip("?").rstrip() + f" {ctx}?",
                "context_label": ctx,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(picked)} items -> {OUT.relative_to(ROOT)}  (LLM calls: {llm.new_calls} new, {llm.replayed} replayed)")


if __name__ == "__main__":
    main()
