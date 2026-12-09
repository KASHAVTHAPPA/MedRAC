"""Sentence embeddings with ONNX Runtime (no PyTorch).

The deployed model is sentence-transformers/all-MiniLM-L6-v2. Its quantised
ONNX export is 23 MB and needs no GPU, which keeps the app small enough for a
serverless function. The steps are exactly what sentence-transformers does
internally:

    tokens -> transformer -> pooling over real tokens -> L2 normalisation

Because every vector has length 1, cosine similarity is just a dot product.

`OnnxEncoder` is the general form. The encoder comparison (experiment A7)
uses it to run other models the same way: BGE-small, MedEmbed-small (a
medical fine-tune of BGE-small) and PubMedBERT embeddings. These models differ
only in pooling (mean or [CLS]), vector size and an optional query prefix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

MAX_TOKENS = 256  # MiniLM was trained with this window


class TextEncoder(Protocol):
    """Anything that turns texts into unit-length vectors (tests use a fake)."""

    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class OnnxEncoder:
    def __init__(
        self,
        model_file: Path,
        tokenizer_file: Path,
        dim: int,
        pooling: str = "mean",
        max_tokens: int = MAX_TOKENS,
        query_prefix: str = "",
        threads: int = 0,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if pooling not in ("mean", "cls"):
            raise ValueError("pooling must be 'mean' or 'cls'")
        self.dim = dim
        self.pooling = pooling
        self.query_prefix = query_prefix
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_file), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = [self._encode_batch(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
        return np.vstack(out)

    def encode_queries(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Some retrieval models (BGE) expect an instruction before a search query."""
        return self.encode([self.query_prefix + t for t in texts], batch_size)

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)

        hidden = self.session.run(None, feeds)[0]  # (batch, tokens, dim)

        if self.pooling == "cls":
            pooled = hidden[:, 0, :]
        else:  # mean pooling: average the token vectors, ignoring padding
            m = mask[:, :, None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        return _normalize(pooled)


class MiniLMEmbedder(OnnxEncoder):
    """all-MiniLM-L6-v2: 6 layers, 384 dimensions, mean pooling (the deployed model)."""

    def __init__(self, model_dir: Path, threads: int = 0) -> None:
        super().__init__(model_dir / "model_quint8_avx2.onnx", model_dir / "tokenizer.json", 384, "mean", threads=threads)


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.clip(norms, 1e-12, None)).astype(np.float32)
