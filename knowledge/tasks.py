import logging

from celery import shared_task
from django.conf import settings
from django.contrib.postgres.search import SearchVector
from django.db import transaction

from .embeddings import get_embedder
from .extract import UnsupportedDocument, chunk_pages, extract_pages
from .models import Chunk, Document, DocumentStatus

log = logging.getLogger(__name__)


@shared_task(acks_late=True)
def ingest_document(document_id: int) -> int:
    """Extract → chunk → embed → index. Idempotent: re-running replaces the document's chunks."""
    doc = Document.objects.get(pk=document_id)
    Document.objects.filter(pk=doc.pk).update(status=DocumentStatus.PROCESSING, error="")
    cfg = settings.SANAD
    try:
        pages = extract_pages(bytes(doc.raw), doc.content_type)
        drafts = chunk_pages(pages, cfg["CHUNK_WORDS"], cfg["CHUNK_OVERLAP_WORDS"])
        if not drafts:
            raise UnsupportedDocument("No extractable text (scanned PDFs need OCR first).")
        vectors = get_embedder().embed_documents([d.text for d in drafts])
    except Exception as exc:  # store the reason on the document instead of losing it in worker logs
        log.exception("ingest failed for document %s", document_id)
        Document.objects.filter(pk=doc.pk).update(status=DocumentStatus.FAILED, error=str(exc)[:500])
        return 0

    with transaction.atomic():
        Chunk.objects.filter(document=doc).delete()
        Chunk.objects.bulk_create(
            Chunk(document=doc, workspace_id=doc.workspace_id, ordinal=d.ordinal, page=d.page, text=d.text, embedding=v)
            for d, v in zip(drafts, vectors, strict=True)
        )
        # Full-text vectors computed by Postgres itself, so keyword search uses the same stemmer as queries.
        Chunk.objects.filter(document=doc).update(search_vector=SearchVector("text", config="english"))
        Document.objects.filter(pk=doc.pk).update(
            status=DocumentStatus.READY, pages=len(pages), chunk_count=len(drafts)
        )
    return len(drafts)
