"""The MedRAC-QA algorithm: safety -> CAG -> RAG -> LLM -> validation -> cache.

    1. screen the question             (safety.screen)
    2. if emergency: return fixed guidance, stop
    3. embed the question               (MiniLM)
    4. CAG: look up the semantic cache  -> validated hit? return it, stop
    5. RAG: retrieve top-k passages
    6. evidence gate: best score < gamma? abstain, stop
    7. LLM writes a cited answer from the passages
    8. validate citations and support   -> failed? safe fallback, stop
    9. store the validated answer in the cache (if the question is cacheable)

The web app offers three modes. Each is a real, separate code path, and each
is one of the baselines of the evaluation:

    "full"      everything above                                   B6 (proposed)
    "rag"       retrieval + LLM + evidence gate + validation, but   B2
                NO cache: every question is retrieved and generated
                afresh ("RAG + LLM, no cache")
    "llm_only"  the LLM answers from its own memory: no retrieval,  B1
                no citations, no evidence checks, no cache. Only
                the emergency screen (step 1-2) still runs, because
                the app must never answer an emergency with an LLM.

The experiments use further variants of the same code (VARIANTS below), so
every baseline differs from the proposed system only in the switches named.
Which cache *policy* applies (exact / plain semantic / gated semantic) is a
property of the cache object, see cache.py.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import safety
from .cache import SemanticCache
from .config import Settings
from .embedder import TextEncoder
from .evidence import sufficiency, validate_answer
from .knowledge import Hit, KnowledgeBase
from .llm import LLMClient, LLMError
from .prompts import grounded_messages, llm_only_messages
from .query_analysis import analyze


@dataclass(frozen=True)
class Variant:
    retrieval: bool = True        # RAG: retrieve evidence and answer from it
    cache: bool = True            # CAG: look up / store answers in the cache
    evidence_gate: bool = True    # abstain when the best passage is below gamma
    validation: bool = True       # reject answers whose sentences are unsupported


VARIANTS: dict[str, Variant] = {
    # offered in the web app
    "full": Variant(),                                                        # B6
    "rag": Variant(cache=False),                                              # B2
    "llm_only": Variant(retrieval=False, cache=False, evidence_gate=False, validation=False),  # B1
    # experiment-only
    "llm_cache": Variant(retrieval=False, evidence_gate=False, validation=False),  # B3/B4 with an exact/plain cache
    "no_gate": Variant(evidence_gate=False),                                  # ablation A1
    "no_validation": Variant(validation=False),                               # ablation A4
}
MODES = ("full", "rag", "llm_only")  # the modes the web API accepts

ABSTAIN_TEXT = (
    "I could not find reliable information about this in the NIH knowledge base, so I "
    "would rather not guess. Please ask a doctor, or rephrase the question if it is "
    "about a specific disease, test or treatment."
)
FALLBACK_TEXT = (
    "I could not write an answer that is fully supported by the sources, so here are "
    "the most relevant passages from NIH instead."
)
NO_LLM_TEXT = "The language model is not configured, so here are the most relevant passages from NIH."


@dataclass
class QAResult:
    question: str
    route: str                 # emergency | cache | rag | abstain | fallback | llm_only | retrieval_only | error
    answer: str
    citations: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    cache: dict | None = None
    evidence_score: float | None = None
    validation: dict | None = None
    profile: dict | None = None
    timings_ms: dict = field(default_factory=dict)
    model: str | None = None
    disclaimer: str = safety.DISCLAIMER
    mode: str = "full"
    usage: dict | None = None  # LLM tokens used to produce this answer (none for a cache hit)
    # On a fallback, the rejected LLM text. Experiments score it; the API never returns it.
    generated: str | None = None

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d.pop("generated")
        return d


def _citation(i: int, hit: Hit) -> dict:
    p = hit.passage
    return {
        "n": i,
        "id": p.id,
        "focus": p.focus,
        "source": p.source,
        "url": p.url,
        "question": p.question,
        "text": p.text,
        "score": round(hit.score, 4),
    }


class MedRACPipeline:
    def __init__(
        self,
        settings: Settings,
        kb: KnowledgeBase,
        encoder: TextEncoder,
        cache: SemanticCache,
        llm: LLMClient | None,
        nli=None,
    ) -> None:
        self.s = settings
        self.kb = kb
        self.encoder = encoder
        self.cache = cache
        self.llm = llm if settings.llm_configured else None
        self.nli = nli

    def answer(self, question: str, mode: str = "full") -> QAResult:
        if mode not in VARIANTS:
            raise ValueError(f"mode must be one of {tuple(VARIANTS)}")
        v = VARIANTS[mode]
        t: dict[str, float] = {}
        start = time.perf_counter()

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            t[name] = round((now - since) * 1000, 1)
            return now

        def done(result: QAResult) -> QAResult:
            t["total"] = round((time.perf_counter() - start) * 1000, 1)
            result.timings_ms, result.mode = t, mode
            return result

        # 1-2. Safety screening (all modes)
        check = safety.screen(question)
        mark = lap("safety", start)
        if check.emergency:
            return done(QAResult(question, "emergency", check.message))

        profile = analyze(question)
        notes = check.notes

        # 3. Embed the question once; the vector is reused by cache and retrieval.
        q_vec = None
        if v.cache or v.retrieval:
            q_vec = self.encoder.encode([question])[0]
            mark = lap("embed", mark)

        # 4. CAG: cache lookup
        cache_info = None
        if v.cache and not check.cacheable:
            cache_info = {"hit": False, "reason": f"not cacheable ({', '.join(check.no_cache_reasons)})", "checks": {}}
        elif v.cache:
            decision = self.cache.lookup(question, q_vec, profile)
            mark = lap("cache_lookup", mark)
            cache_info = decision.to_dict()
            if decision.hit and decision.entry:
                return done(QAResult(question, "cache", decision.entry.answer, decision.entry.citations, notes,
                                     cache_info, profile=profile.to_dict()))

        if not v.retrieval:
            return done(self._ungrounded(question, notes, profile, q_vec, cache_info, v, check.cacheable, t))

        # 5. RAG: retrieve evidence
        hits = self.kb.search(q_vec, self.s.top_k, query=question)
        mark = lap("retrieve", mark)
        citations = [_citation(i, h) for i, h in enumerate(hits, start=1)]

        # 6. Evidence sufficiency gate
        enough, best = sufficiency(hits, self.s.evidence_threshold)
        if v.evidence_gate and not enough:
            return done(QAResult(question, "abstain", ABSTAIN_TEXT, [], notes, cache_info, best,
                                 profile=profile.to_dict()))

        if self.llm is None:
            return done(QAResult(question, "retrieval_only", NO_LLM_TEXT, citations[:3], notes, cache_info, best,
                                 profile=profile.to_dict()))

        # 7. Grounded generation
        try:
            reply = self.llm.chat(grounded_messages(question, citations))
        except LLMError as e:
            return done(QAResult(question, "error", f"{NO_LLM_TEXT} ({e})", citations[:3], notes, cache_info, best,
                                 profile=profile.to_dict()))
        mark = lap("generate", mark)
        usage = {"prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens}

        # 8. Validate citations and support (always measured; enforced only if switched on)
        validation = validate_answer(reply.text, [h.passage.text for h in hits], self.kb.vectors(hits), self.encoder,
                                     self.s.support_threshold, self.s.max_unsupported_rate, self.nli)
        mark = lap("validate", mark)
        if v.validation and not validation.passed:
            return done(QAResult(question, "fallback", FALLBACK_TEXT, citations[:3], notes, cache_info, best,
                                 validation.to_dict(), profile.to_dict(), model=reply.model, usage=usage,
                                 generated=reply.text))

        # 9. Admit the answer to the cache
        used = sorted({c["n"] for c in citations if f"[{c['n']}]" in reply.text})
        shown = [c for c in citations if c["n"] in used]
        if v.cache and check.cacheable and validation.passed:
            self.cache.store(question, q_vec, profile, reply.text, shown)
            lap("cache_store", mark)

        return done(QAResult(question, "rag", reply.text, shown, notes, cache_info, best,
                             validation.to_dict(), profile.to_dict(), model=reply.model, usage=usage))

    def _ungrounded(self, question, notes, profile, q_vec, cache_info, v: Variant, cacheable: bool, t) -> QAResult:
        """The LLM answers from its own knowledge (baseline B1, or B3/B4 with a cache in front)."""
        if self.llm is None:
            return QAResult(question, "error", "The language model is not configured.", notes=notes)
        try:
            reply = self.llm.chat(llm_only_messages(question))
        except LLMError as e:
            return QAResult(question, "error", str(e), notes=notes)
        t["generate"] = round(reply.latency_ms, 1)
        if v.cache and cacheable:
            self.cache.store(question, q_vec, profile, reply.text, [])
        return QAResult(question, "llm_only", reply.text, [], notes, cache_info, profile=profile.to_dict(),
                        model=reply.model,
                        usage={"prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens})
