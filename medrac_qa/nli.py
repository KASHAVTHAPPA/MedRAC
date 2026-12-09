"""Natural language inference (NLI) for claim checking.

The similarity test in evidence.py asks "is this sentence about the same thing
as the passage?". It cannot tell "Hepatitis A is contagious" from "Hepatitis A
is not contagious": both sentences are close to the passage. An NLI model asks
the question that matters: does the passage (premise) *entail* the sentence
(hypothesis), contradict it, or neither?

Model: cross-encoder/nli-deberta-v3-xsmall (He et al., DeBERTa-v3; trained on
SNLI and MultiNLI), quantised ONNX, about 90 MB, CPU only. It reads the premise
and hypothesis together and outputs three logits:
    0 contradiction, 1 entailment, 2 neutral.

A whole 180-word passage is a poor premise for a model trained on
single-sentence pairs: it tends to answer "neutral" even when one sentence of
the passage states the claim almost word for word. So, following SummaC
(Laban et al., 2022), each passage is cut into windows of two consecutive
sentences; a claim's entailment score is its best score over the windows. To keep
the cost down, only the four windows sharing the most words with the claim are
scored.
A claim counts as contradicted only when no window entails it and at least
one window contradicts it.

It is optional (VALIDATOR=nli). The deployed default stays the similarity
test, which needs no extra model; experiments/eval_nli.py compares the two.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .text import split_sentences

CONTRADICTION, ENTAILMENT, NEUTRAL = 0, 1, 2
WINDOW = 2  # sentences per premise window


MAX_WINDOWS = 4  # windows per (passage, claim) actually scored, chosen by word overlap

_TOKEN = re.compile(r"[a-z0-9]+")


def windows(passage: str, size: int = WINDOW) -> list[str]:
    sents = split_sentences(passage)
    if len(sents) <= size:
        return [" ".join(sents)] if sents else [passage]
    return [" ".join(sents[i : i + size]) for i in range(len(sents) - size + 1)]


def best_windows(passage: str, claim: str, k: int = MAX_WINDOWS) -> list[str]:
    """The k windows sharing the most words with the claim. A window that entails a
    claim almost always shares its key words, so scoring only these keeps the result
    while cutting the cost of a long passage several times over."""
    ws = windows(passage)
    if len(ws) <= k:
        return ws
    c = set(_TOKEN.findall(claim.lower()))
    overlap = [len(c & set(_TOKEN.findall(w.lower()))) for w in ws]
    order = sorted(range(len(ws)), key=lambda i: -overlap[i])[:k]
    return [ws[i] for i in sorted(order)]


class NLIChecker:
    def __init__(self, model_dir: Path, max_tokens: int = 512, threads: int = 0) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        pad = self.tokenizer.token_to_id("[PAD]") or 0
        self.tokenizer.enable_padding(pad_id=pad, pad_token="[PAD]")
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def probabilities(self, premises: list[str], hypotheses: list[str], batch_size: int = 16) -> np.ndarray:
        """Row i: P(contradiction), P(entailment), P(neutral) of hypotheses[i] given premises[i]."""
        if not premises:
            return np.zeros((0, 3), dtype=np.float32)
        out = []
        for i in range(0, len(premises), batch_size):
            enc = self.tokenizer.encode_batch(list(zip(premises[i : i + batch_size], hypotheses[i : i + batch_size])))
            feeds = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            logits = self.session.run(None, feeds)[0].astype(np.float64)
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits)
            out.append((p / p.sum(axis=1, keepdims=True)).astype(np.float32))
        return np.vstack(out)

    def support(self, passages: list[str], claims: list[str], max_windows: int = MAX_WINDOWS) -> tuple[np.ndarray, np.ndarray]:
        """For each (passage, claim) pair: best P(entailment) and best P(contradiction) over the
        passage's sentence windows. Identical (window, claim) pairs are scored once."""
        pairs: dict[tuple[str, str], int] = {}
        plan = []
        for passage, claim in zip(passages, claims):
            ids = [pairs.setdefault((w, claim), len(pairs)) for w in best_windows(passage, claim, max_windows)]
            plan.append(ids)
        unique = list(pairs)
        probs = self.probabilities([w for w, _ in unique], [c for _, c in unique])
        entail = np.array([probs[ids, ENTAILMENT].max() for ids in plan], dtype=np.float32)
        contra = np.array([probs[ids, CONTRADICTION].max() for ids in plan], dtype=np.float32)
        return entail, contra
