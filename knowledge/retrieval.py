"""Hybrid retrieval: pgvector cosine search + Postgres full-text search, fused with
Reciprocal Rank Fusion (RRF).

Why both: vector search finds paraphrases ("annual leave" ≈ "vacation days"), keyword search
nails exact terms vectors blur (error codes, names, clause numbers). RRF merges the two ranked
lists using ranks only, so the incomparable scores (cosine distance vs ts_rank) never need
calibrating against each other.
"""

from dataclasses import dataclass, field

from django.conf import settings
from django.contrib.postgres.search import SearchQuery, SearchRank
from django.db.models import F
from opentelemetry import trace
from pgvector.django import CosineDistance

from .embeddings import get_embedder
from .models import Chunk, DocumentStatus

tracer = trace.get_tracer(__name__)


@dataclass
class Hit:
    chunk: Chunk
    score: float = 0.0
    vector_rank: int | None = None
    keyword_rank: int | None = None
    distance: float | None = None
    sources: list[str] = field(default_factory=list)


def _base(workspace, document_ids=None):
    qs = Chunk.objects.filter(workspace=workspace, document__status=DocumentStatus.READY).select_related("document")
    return qs.filter(document_id__in=document_ids) if document_ids else qs


def vector_search(workspace, query: str, k: int, document_ids=None) -> list[tuple[Chunk, float]]:
    qvec = get_embedder().embed_query(query)
    max_d = settings.SANAD["MAX_VECTOR_DISTANCE"]
    rows = (
        _base(workspace, document_ids)
        .annotate(distance=CosineDistance("embedding", qvec))
        .filter(distance__lte=max_d)
        .order_by("distance")[:k]
    )
    return [(c, c.distance) for c in rows]


def keyword_search(workspace, query: str, k: int, document_ids=None) -> list[Chunk]:
    q = SearchQuery(query, search_type="websearch", config="english")
    rows = (
        _base(workspace, document_ids)
        .filter(search_vector=q)
        .annotate(rank=SearchRank(F("search_vector"), q))
        .order_by("-rank")[:k]
    )
    return list(rows)


def rrf_fuse(ranked_lists: dict[str, list[int]], k_const: int) -> dict[int, tuple[float, dict[str, int]]]:
    """Fuse ranked lists of ids. Returns id -> (score, {list_name: 1-based rank})."""
    fused: dict[int, tuple[float, dict[str, int]]] = {}
    for name, ids in ranked_lists.items():
        for rank, item_id in enumerate(ids, start=1):
            score, ranks = fused.get(item_id, (0.0, {}))
            fused[item_id] = (score + 1.0 / (k_const + rank), ranks | {name: rank})
    return fused


def hybrid_search(workspace, query: str, k: int | None = None, document_ids=None) -> list[Hit]:
    cfg = settings.SANAD
    k = k or cfg["TOP_K"]
    pool = k * 3  # over-fetch from each retriever so fusion has something to work with
    with tracer.start_as_current_span("rag.retrieve") as span:
        vec = vector_search(workspace, query, pool, document_ids)
        kw = keyword_search(workspace, query, pool, document_ids)
        chunks = {c.pk: c for c, _ in vec} | {c.pk: c for c in kw}
        distances = {c.pk: d for c, d in vec}
        fused = rrf_fuse({"vector": [c.pk for c, _ in vec], "keyword": [c.pk for c in kw]}, cfg["RRF_K"])
        hits = [
            Hit(
                chunk=chunks[cid],
                score=score,
                vector_rank=ranks.get("vector"),
                keyword_rank=ranks.get("keyword"),
                distance=distances.get(cid),
                sources=sorted(ranks),
            )
            for cid, (score, ranks) in fused.items()
        ]
        hits.sort(key=lambda h: (-h.score, h.chunk.pk))
        span.set_attribute("rag.vector_hits", len(vec))
        span.set_attribute("rag.keyword_hits", len(kw))
        span.set_attribute("rag.returned", min(k, len(hits)))
        return hits[:k]
