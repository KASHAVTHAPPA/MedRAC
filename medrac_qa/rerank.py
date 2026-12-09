"""Optional cross-encoder re-ranking of retrieved passages.

A bi-encoder (MiniLM) embeds the question and each passage separately, which is
what makes searching 27,470 passages take milliseconds. A cross-encoder reads the
question and one passage *together* and outputs a single relevance score, which
is usually more accurate but far too slow to apply to the whole corpus. The usual
compromise is to retrieve a few dozen candidates with the bi-encoder and let the
cross-encoder re-order them (Nogueira and Cho, 2019).

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (trained on MS MARCO web search),
8-bit ONNX, 23 MB, CPU only. Used by experiments/eval_retrieval_final.py
(ablation A6); not enabled in the deployed pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class CrossEncoderReranker:
    def __init__(self, model_dir: Path, max_tokens: int = 384, threads: int = 0) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def scores(self, query: str, passages: list[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(passages), batch_size):
            enc = self.tokenizer.encode_batch([(query, p) for p in passages[i : i + batch_size]])
            feeds = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            out.append(self.session.run(None, feeds)[0].reshape(-1))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def rerank(self, query: str, rows: list[int], texts: list[str]) -> list[int]:
        """Re-order candidate rows (and their texts) by cross-encoder score, best first."""
        s = self.scores(query, texts)
        return [rows[i] for i in np.argsort(-s, kind="stable")]
