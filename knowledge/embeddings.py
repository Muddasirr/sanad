"""Embedding backends behind one interface, chosen by ``SANAD["EMBEDDER"]``."""

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

from django.conf import settings

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the to was were with".split())


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Offline feature-hashing embedder (unigrams + bigrams, signed, L2-normalised).

    Not semantic like a neural model, but deterministic, dependency-free and good enough for
    tests, CI and demos. Swap in ``voyage`` for real semantic search; the pipeline is identical.
    """

    def __init__(self, dim: int):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        tokens = [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        v = [0.0] * self.dim
        for f in features:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class VoyageEmbedder:
    """Voyage AI embeddings (Anthropic's recommended embedding provider). Needs VOYAGE_API_KEY."""

    def __init__(self, dim: int, model: str):
        import voyageai  # optional dependency

        self.dim, self.model, self.client = dim, model, voyageai.Client()

    def _embed(self, texts, input_type):
        out = []
        for i in range(0, len(texts), 128):  # API batch limit
            r = self.client.embed(
                texts[i : i + 128], model=self.model, input_type=input_type, output_dimension=self.dim
            )
            out.extend(r.embeddings)
        return out

    def embed_documents(self, texts):
        return self._embed(texts, "document")

    def embed_query(self, text):
        return self._embed([text], "query")[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    cfg = settings.SANAD
    if cfg["EMBEDDER"] == "voyage":
        return VoyageEmbedder(cfg["EMBEDDING_DIM"], cfg["VOYAGE_MODEL"])
    return HashingEmbedder(cfg["EMBEDDING_DIM"])
