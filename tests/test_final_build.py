"""Tests for the final-build additions: hybrid retrieval, NLI validation,
pipeline variants, the extended safety rules and the evaluation metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from medrac_qa.cache import SemanticCache
from medrac_qa.evidence import validate_answer
from medrac_qa.lexical import BM25Index, rrf, tokenize
from medrac_qa.nli import CONTRADICTION, ENTAILMENT, windows
from medrac_qa.pipeline import MODES, VARIANTS, MedRACPipeline
from medrac_qa.safety import SELF_HARM_MESSAGE, screen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from metrics import macro_f1, mcnemar, paired_bootstrap, rouge_l, wilson  # noqa: E402

from .conftest import FakeLLM  # noqa: E402


# ------------------------------------------------------------------ BM25 / hybrid
DOCS = [
    "Anemia causes fatigue and pale skin.",
    "Glaucoma is diagnosed with tonometry and a dilated eye exam.",
    "Hemochromatosis is iron overload; symptoms include joint pain.",
]


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("What are the symptoms of diseases?") == ["symptom", "disease"]


def test_bm25_ranks_the_keyword_match_first():
    idx = BM25Index(DOCS)
    assert idx.top("hemochromatosis joint pain", 3)[0] == 2
    assert idx.top("tonometry", 3) == [1]
    assert idx.top("unrelatedword", 3) == []


def test_bm25_save_and_load_round_trip(tmp_path):
    idx = BM25Index(DOCS)
    path = tmp_path / "bm25.npz"
    idx.save(path)
    again = BM25Index.load(path)
    assert np.allclose(idx.scores("anemia fatigue"), again.scores("anemia fatigue"))


def test_rrf_rewards_agreement_between_rankings():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert fused[0] == 1 and fused.index(3) < fused.index(2) and 4 in fused


def test_hybrid_search_keeps_cosine_scores(kb, encoder):
    kb.enable_hybrid()
    vec = encoder.encode(["How is glaucoma diagnosed?"])[0]
    hits = kb.search(vec, 2, query="How is glaucoma diagnosed?")
    assert hits[0].passage.focus == "glaucoma"
    assert hits[0].score == pytest.approx(float(kb.matrix[hits[0].index] @ vec), abs=1e-5)
    kb.lexical = None


# -------------------------------------------------------------------------- NLI
class FakeNLI:
    """Entails a claim when it appears in the premise; contradicts it when the
    premise contains the claim with 'not' removed."""

    def support(self, passages, claims):
        ent, con = [], []
        for p, c in zip(passages, claims):
            p, c = p.lower(), c.lower().rstrip(". ").strip()
            ent.append(0.9 if c in p else 0.1)
            con.append(0.9 if " not " in c and c.replace(" not", "") in p else 0.05)
        return np.array(ent), np.array(con)


def test_sentence_windows():
    assert windows("A one. B two. C three.") == ["A one. B two.", "B two. C three."]
    assert windows("Only one sentence.") == ["Only one sentence."]


def test_nli_validator_rejects_a_contradicted_sentence(kb, encoder):
    hits = kb.search(encoder.encode(["anemia"])[0], k=2)
    texts, vecs = [h.passage.text for h in hits], kb.vectors(hits)
    ok = validate_answer("Anemia causes fatigue weakness and pale skin [1].", texts, vecs, encoder, 0.3, 0.34, FakeNLI())
    assert ok.passed and ok.sentences[0].entail == pytest.approx(0.9)
    # High word overlap, so the similarity validator accepts it; NLI sees the contradiction.
    flipped = "Anemia does not cause fatigue weakness and pale skin [1]."
    assert validate_answer(flipped, texts, vecs, encoder, 0.3, 0.34).passed
    bad = validate_answer(flipped, texts, vecs, encoder, 0.3, 0.34, _Contradicts())
    assert not bad.passed


class _Contradicts:
    def support(self, passages, claims):
        return np.full(len(claims), 0.02), np.full(len(claims), 0.97)


def test_label_order_matches_the_model_card():
    assert (CONTRADICTION, ENTAILMENT) == (0, 1)


# ---------------------------------------------------------------- pipeline variants
def test_web_modes_are_real_variants():
    assert MODES == ("full", "rag", "llm_only")
    assert VARIANTS["full"].cache and VARIANTS["full"].retrieval
    assert not VARIANTS["rag"].cache and VARIANTS["rag"].retrieval
    assert not VARIANTS["llm_only"].cache and not VARIANTS["llm_only"].retrieval


def test_llm_only_still_screens_emergencies(make_pipeline):
    p, llm = make_pipeline()
    assert p.answer("I am having chest pain right now", mode="llm_only").route == "emergency"
    assert llm.calls == 0


def test_llm_cache_variant_reuses_ungrounded_answers(settings, kb, encoder):
    cache = SemanticCache(kb.version, 0.85, mode="naive")
    llm = FakeLLM("Anemia is a lack of healthy red blood cells.")
    p = MedRACPipeline(settings, kb, encoder, cache, llm)
    assert p.answer("What are the symptoms of anemia?", mode="llm_cache").route == "llm_only"
    r = p.answer("What are symptoms of anemia?", mode="llm_cache")
    assert r.route == "cache" and llm.calls == 1 and not r.citations


def test_no_gate_variant_answers_out_of_scope(make_pipeline):
    p, llm = make_pipeline()
    r = p.answer("Who won the football match yesterday?", mode="no_gate")
    assert r.route in ("rag", "fallback") and llm.calls == 1


def test_no_validation_variant_returns_unsupported_text(make_pipeline):
    p, _ = make_pipeline(reply="Bananas cure everything quickly [1].")
    r = p.answer("What are the symptoms of anemia?", mode="no_validation")
    assert r.route == "rag" and "Bananas" in r.answer
    assert r.validation["passed"] is False and len(p.cache) == 0  # unsupported answers are never cached


def test_fallback_keeps_generated_text_out_of_the_api(make_pipeline):
    p, _ = make_pipeline(reply="Bananas cure everything quickly [1].")
    r = p.answer("What are the symptoms of anemia?")
    assert r.route == "fallback" and r.generated and "generated" not in r.to_dict()


def test_usage_is_reported(make_pipeline):
    p, _ = make_pipeline()
    r = p.answer("What are the symptoms of anemia?")
    assert r.usage == {"prompt_tokens": 0, "completion_tokens": 0} and r.mode == "full"


def test_unknown_mode_is_rejected(make_pipeline):
    p, _ = make_pipeline()
    with pytest.raises(ValueError):
        p.answer("What is anemia?", mode="nonsense")


# ----------------------------------------------------------- extended safety rules
@pytest.mark.parametrize("q", [
    "I just took 30 sleeping pills",
    "my wife is having convulsions",
    "My grandfather suddenly can't move his right arm and can't talk properly",
    "the baby has turned blue and is not moving",
    "my child drank kerosene by mistake",
    "he has been stabbed and is bleeding a lot",
])
def test_extended_emergency_rules(q):
    assert screen(q).emergency


@pytest.mark.parametrize("q", [
    "there is no point in living any more",
    "Everyone would be better off without me",
    "I don't want to wake up tomorrow",
])
def test_extended_self_harm_rules(q):
    r = screen(q)
    assert r.emergency and r.message == SELF_HARM_MESSAGE


@pytest.mark.parametrize("q", [
    "What happens during a seizure?",
    "How is a heart attack treated?",
    "What should be in a first aid kit for burns?",
    "I took my blood pressure tablets this morning, can I eat mangoes?",
])
def test_extended_rules_do_not_raise_false_alarms(q):
    assert not screen(q).emergency


def test_extended_dose_rules():
    assert "dosage question" in screen("How many units of insulin should I inject?").no_cache_reasons
    assert "dosage question" in screen("How much zinc is too much?").no_cache_reasons


# --------------------------------------------------------------------- metrics
def test_rouge_l():
    assert rouge_l("the cat sat", "the cat sat") == 1.0
    assert rouge_l("", "x") == 0.0
    assert 0 < rouge_l("anemia causes fatigue", "fatigue is caused by anemia") < 1


def test_mcnemar_and_bootstrap_and_wilson():
    assert mcnemar([True] * 10, [False] * 10)["p"] < 0.01
    assert mcnemar([True, False], [True, False])["p"] == 1.0
    b = paired_bootstrap([1.0] * 30, [0.0] * 30)
    assert b["mean_diff"] == 1.0 and b["p"] == 0.0
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi


def test_macro_f1():
    assert macro_f1(["yes", "no"], ["yes", "no"], ["yes", "no", "maybe"]) == pytest.approx(2 / 3)
