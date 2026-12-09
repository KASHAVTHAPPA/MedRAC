"""Encoders compared in experiment A7 (all run through ONNX Runtime on CPU).

The deployed model is MiniLM. The others are downloaded with
`python scripts/download_data.py --extra` into models/extra/ and are used
only by the experiments.
"""

from __future__ import annotations

from common import ROOT

from medrac_qa.embedder import MiniLMEmbedder, OnnxEncoder

EXTRA = ROOT / "models" / "extra"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "

# name -> (description, dim, pooling, max tokens, query prefix)
SPECS = {
    "minilm": ("all-MiniLM-L6-v2 (general, 6 layers; deployed)", 384, "mean", 256, ""),
    "bge-small": ("BGE-small-en-v1.5 (general retrieval, 12 layers)", 384, "cls", 512, BGE_PREFIX),
    "medembed-small": ("MedEmbed-small-v0.1 (BGE-small fine-tuned on medical data)", 384, "cls", 512, BGE_PREFIX),
    "pubmedbert": ("PubMedBERT embeddings (biomedical, 12 layers, base size)", 768, "mean", 512, ""),
}


def load_encoder(name: str) -> OnnxEncoder:
    if name == "minilm":
        enc = MiniLMEmbedder(ROOT / "models" / "minilm")
        enc.query_prefix = ""
        return enc
    _, dim, pooling, max_tokens, prefix = SPECS[name]
    d = EXTRA / name
    return OnnxEncoder(d / "model.onnx", d / "tokenizer.json", dim, pooling, max_tokens, prefix)
