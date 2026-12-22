"""Local text embeddings and a tiny cosine-similarity vector store.

Used for starting-design retrieval, the knowledge index and memory banks, so
all three use the same model. Settings come from [embeddings] in
configs/models.toml.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from rtl_harness.core.model_config import _load


def embedding_settings() -> dict:
    cfg = dict(_load().get("embeddings", {}))
    cfg.setdefault("backend", "fastembed")
    cfg.setdefault("model", "BAAI/bge-base-en-v1.5")
    return cfg


def embedding_model_name() -> str:
    cfg = embedding_settings()
    return f"{cfg['backend']}:{cfg['model']}"


@lru_cache(maxsize=1)
def _fastembed(model: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model)


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """Return L2-normalised embeddings, shape (len(texts), dim)."""
    texts = [str(t) for t in texts]
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    cfg = embedding_settings()
    if cfg["backend"] == "fastembed":
        vecs = np.array(list(_fastembed(cfg["model"]).embed(texts)), dtype=np.float32)
    elif cfg["backend"] == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        resp = client.embeddings.create(input=texts, model=cfg["model"])
        vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
    else:
        raise ValueError(f"unknown embeddings backend {cfg['backend']!r}")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.maximum(norms, 1e-12)


def embed_text(text: str) -> np.ndarray:
    return embed_texts([text])[0]


class VectorStore:
    """Records (dicts) plus a normalised embedding matrix, saved as .npz + .jsonl."""

    def __init__(self, records: list[dict], vectors: np.ndarray, model: str):
        self.records = records
        self.vectors = vectors
        self.model = model

    @classmethod
    def build(cls, records: list[dict], text_key: str) -> "VectorStore":
        vecs = embed_texts([r[text_key] for r in records])
        return cls(records, vecs, embedding_model_name())

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), vectors=self.vectors)
        with path.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
            f.write(json.dumps({"_meta": {"model": self.model, "count": len(self.records)}}) + "\n")
            for r in self.records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        path = Path(path)
        lines = path.with_suffix(".jsonl").read_text(encoding="utf-8").split("\n")  # not splitlines(): text may hold U+2028
        meta = json.loads(lines[0])["_meta"]
        records = [json.loads(line) for line in lines[1:] if line.strip()]
        vectors = np.load(path.with_suffix(".npz"))["vectors"]
        if meta["model"] != embedding_model_name():
            raise ValueError(
                f"{path} was built with {meta['model']} but the config uses "
                f"{embedding_model_name()}; rebuild it"
            )
        return cls(records, vectors, meta["model"])

    @staticmethod
    def exists(path: Path) -> bool:
        path = Path(path)
        return path.with_suffix(".jsonl").exists() and path.with_suffix(".npz").exists()

    def query(self, text: str, top_k: int = 5) -> list[tuple[float, dict]]:
        if not self.records:
            return []
        sims = self.vectors @ embed_text(text)
        order = np.argsort(-sims)[:top_k]
        return [(float(sims[i]), self.records[i]) for i in order]

    def query_many(self, texts: Iterable[str], top_k: int = 5) -> list[tuple[float, dict]]:
        out = []
        for t in texts:
            out.extend(self.query(t, top_k))
        return out
