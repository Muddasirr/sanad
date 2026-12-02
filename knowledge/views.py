import hashlib

from django.db import IntegrityError, transaction
from rest_framework import generics, status
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from workspaces.models import Role
from workspaces.permissions import WorkspaceRole

from .generation import GenerationError, answer
from .models import Document
from .retrieval import hybrid_search
from .serializers import AskSerializer, DocumentSerializer, SearchSerializer, UploadSerializer
from .tasks import ingest_document


def _hit_json(i, h):
    return {
        "source": i,
        "document_id": h.chunk.document_id,
        "title": h.chunk.document.title,
        "page": h.chunk.page,
        "text": h.chunk.text,
        "score": round(h.score, 5),
        "matched_by": h.sources,
    }


class DocumentListCreateView(generics.ListAPIView):
    serializer_class = DocumentSerializer
    permission_classes = [WorkspaceRole]
    required_roles = {"GET": Role.MEMBER, "POST": Role.EDITOR}

    def get_queryset(self):
        return Document.objects.filter(workspace=self.request.workspace).defer("raw").order_by("-created_at")

    def post(self, request, workspace_slug):
        s = UploadSerializer(data=request.data)
        s.is_valid(raise_exception=True)
        f = s.validated_data["file"]
        raw = f.read()
        digest = hashlib.sha256(raw).hexdigest()
        existing = Document.objects.filter(workspace=request.workspace, content_hash=digest).first()
        if existing:  # same bytes already indexed in this workspace: don't pay to embed them twice
            return Response(DocumentSerializer(existing).data, status=status.HTTP_200_OK)
        try:
            with transaction.atomic():
                doc = Document.objects.create(
                    workspace=request.workspace,
                    title=s.validated_data.get("title") or f.name,
                    filename=f.name,
                    content_type=f.normalized_type,
                    content_hash=digest,
                    raw=raw,
                    created_by=request.user,
                )
        except IntegrityError:  # concurrent upload of the same file won the race
            doc = Document.objects.get(workspace=request.workspace, content_hash=digest)
            return Response(DocumentSerializer(doc).data, status=status.HTTP_200_OK)
        transaction.on_commit(lambda: ingest_document.delay(doc.pk))
        return Response(DocumentSerializer(doc).data, status=status.HTTP_202_ACCEPTED)


class DocumentDetailView(generics.RetrieveDestroyAPIView):
    serializer_class = DocumentSerializer
    permission_classes = [WorkspaceRole]
    required_roles = {"GET": Role.MEMBER, "DELETE": Role.EDITOR}

    def get_queryset(self):
        return Document.objects.filter(workspace=self.request.workspace).defer("raw")


class SearchView(APIView):
    permission_classes = [WorkspaceRole]

    def post(self, request, workspace_slug):
        s = SearchSerializer(data=request.data)
        s.is_valid(raise_exception=True)
        d = s.validated_data
        hits = hybrid_search(request.workspace, d["query"], d.get("k"), d.get("document_ids"))
        return Response({"results": [_hit_json(i, h) for i, h in enumerate(hits, start=1)]})


class AskView(APIView):
    permission_classes = [WorkspaceRole]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "ask"

    def post(self, request, workspace_slug):
        s = AskSerializer(data=request.data)
        s.is_valid(raise_exception=True)
        d = s.validated_data
        hits = hybrid_search(request.workspace, d["question"], document_ids=d.get("document_ids"))
        try:
            result = answer(d["question"], hits)
        except GenerationError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        cited = set(result.cited)
        return Response(
            {
                "answer": result.text,
                "grounded": result.grounded,
                "model": result.model,
                "citations": [_hit_json(i, h) for i, h in enumerate(hits, start=1) if i in cited],
            }
        )
