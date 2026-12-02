from django.conf import settings
from rest_framework import serializers

from .extract import SUPPORTED
from .models import Document


class DocumentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Document
        fields = ["id", "title", "filename", "content_type", "status", "error", "pages", "chunk_count", "created_at"]
        read_only_fields = fields


class UploadSerializer(serializers.Serializer):
    file = serializers.FileField()
    title = serializers.CharField(max_length=255, required=False)

    def validate_file(self, f):
        if f.size > settings.SANAD["MAX_UPLOAD_BYTES"]:
            raise serializers.ValidationError("File is too large.")
        content_type = (f.content_type or "").split(";")[0]
        if f.name.lower().endswith(".md"):
            content_type = "text/markdown"
        if content_type not in SUPPORTED:
            raise serializers.ValidationError("Upload a PDF, .txt or .md file.")
        f.normalized_type = content_type
        return f


class SearchSerializer(serializers.Serializer):
    query = serializers.CharField(max_length=500)
    k = serializers.IntegerField(min_value=1, max_value=20, required=False)
    document_ids = serializers.ListField(child=serializers.IntegerField(), required=False, max_length=50)


class AskSerializer(serializers.Serializer):
    question = serializers.CharField(max_length=1000)
    document_ids = serializers.ListField(child=serializers.IntegerField(), required=False, max_length=50)
