import math

import pytest

from knowledge.embeddings import HashingEmbedder
from knowledge.extract import chunk_pages
from knowledge.models import Chunk, Document
from knowledge.retrieval import rrf_fuse

from .conftest import LEAVE_POLICY, make_pdf, member, upload

pytestmark = pytest.mark.django_db(transaction=True)


def test_chunking_overlaps_and_keeps_pages():
    words = " ".join(f"w{i}" for i in range(25))
    drafts = chunk_pages([(1, words), (2, "short page")], words_per_chunk=10, overlap=3)
    assert [d.page for d in drafts] == [1, 1, 1, 1, 2]  # windows start at words 0, 7, 14, 21
    assert drafts[0].text.split()[-3:] == drafts[1].text.split()[:3]  # overlap preserved
    assert drafts[3].text.split()[-1] == "w24"  # nothing dropped at the end
    with pytest.raises(ValueError):
        chunk_pages([(1, words)], words_per_chunk=5, overlap=5)


def test_hashing_embedder_is_normalised_and_meaningful():
    e = HashingEmbedder(512)
    a, b, c = e.embed_documents(["paid annual leave days", "annual leave days paid", "laptop disk encryption"])
    cos = lambda x, y: sum(p * q for p, q in zip(x, y, strict=True))  # noqa: E731
    assert math.isclose(cos(a, a), 1.0, rel_tol=1e-9)
    assert cos(a, b) > cos(a, c)


def test_rrf_rewards_agreement_between_retrievers():
    fused = rrf_fuse({"vector": [1, 2, 3], "keyword": [3, 4]}, k_const=60)
    assert max(fused, key=lambda i: fused[i][0]) == 3  # in both lists beats rank 1 in one
    assert fused[3][1] == {"vector": 3, "keyword": 1}


def test_upload_ingests_text(editor, ws):
    resp = upload(editor, "leave.txt", LEAVE_POLICY)
    assert resp.status_code == 202
    doc = Document.objects.get(pk=resp.json()["id"])
    assert doc.status == "ready" and doc.chunk_count >= 1
    chunk = Chunk.objects.filter(document=doc).first()
    assert chunk.search_vector is not None and len(chunk.embedding) == 512


def test_pdf_pages_are_tracked(editor):
    pdf = make_pdf(
        ["Overtime is paid at one and a half times the hourly rate.", "Night shifts receive a meal stipend."]
    )
    resp = upload(editor, "handbook.pdf", pdf, content_type="application/pdf")
    doc = Document.objects.get(pk=resp.json()["id"])
    assert doc.status == "ready" and doc.pages == 2
    assert list(doc.chunks.values_list("page", flat=True)) == [1, 2]


def test_duplicate_upload_is_not_reindexed(editor):
    first = upload(editor, "leave.txt", LEAVE_POLICY)
    second = upload(editor, "leave-copy.txt", LEAVE_POLICY)
    assert second.status_code == 200 and second.json()["id"] == first.json()["id"]
    assert Document.objects.count() == 1


def test_empty_document_fails_with_reason(editor):
    resp = upload(editor, "blank.txt", "   \n  ")
    doc = Document.objects.get(pk=resp.json()["id"])
    assert doc.status == "failed" and "No extractable text" in doc.error


def test_rejects_unsupported_files(editor):
    assert upload(editor, "photo.png", b"\x89PNG", content_type="image/png").status_code == 400


def test_roles_and_isolation(ws, reader):
    assert upload(reader, "x.txt", "hello world").status_code == 403  # members can't upload
    from workspaces.models import Role, Workspace

    Workspace.objects.create(name="Other", slug="other")
    outsider = member(Workspace.objects.get(slug="other"), "outsider", Role.EDITOR)
    assert outsider.get("/api/workspaces/acme/documents/").status_code == 404
