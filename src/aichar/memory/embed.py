"""Finding memories by meaning: turns a sentence into a vector.

The model is the ONNX version of bge-small-en-v1.5 (huggingface.co/Xenova/bge-small-en-v1.5), placed in
data/models/bge-small-en-v1.5/ as model.onnx (133 MB) and tokenizer.json. CPU only, no paid API.
If it cannot be loaded (library or files missing), Embedder.load() returns None and the memory service matches by wording only.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

log = logging.getLogger(__name__)

MAX_TOKENS = 128  # Memories are 1-2 sentences, so 128 tokens is plenty and faster


class Embedder:
    """For bge: take the [CLS] output and L2-normalize; dot product then equals cosine similarity."""

    def __init__(self, session, tokenizer, name: str) -> None:
        self._session = session
        self._tok = tokenizer
        self.name = name
        self._inputs = {i.name for i in session.get_inputs()}

    @classmethod
    def load(cls, model_dir: str | Path) -> Embedder | None:
        d = Path(model_dir)
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError:
            log.warning("onnxruntime/tokenizers not installed; memory using lexical matching only")
            return None
        if not (d / "model.onnx").exists() or not (d / "tokenizer.json").exists():
            log.warning("Embedding model file not found at %s; memory using lexical matching only", d)
            return None
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2  # Limit CPU thread usage
            session = ort.InferenceSession(str(d / "model.onnx"), opts, providers=["CPUExecutionProvider"])
            tok = Tokenizer.from_file(str(d / "tokenizer.json"))
            tok.enable_truncation(MAX_TOKENS)
            tok.enable_padding()
        except Exception:
            log.exception("Failed to load embedding model; memory using lexical matching only")
            return None
        log.info("Embedding model loaded %s", d.name)
        return cls(session, tok, d.name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of sentences into normalized vectors. Synchronous CPU work; callers should offload to a thread."""
        import numpy as np

        if not texts:
            return []
        enc = self._tok.encode_batch([t or " " for t in texts])
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        out = self._session.run(None, feed)[0]  # [batch, length, size]
        cls = out[:, 0, :]
        cls = cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)
        return [row.astype(float).tolist() for row in cls]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two normalized vectors."""
    return sum(x * y for x, y in zip(a, b)) if a and b else 0.0


def norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))
