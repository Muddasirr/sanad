from django.contrib import admin

from .models import Document


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ["title", "workspace", "status", "chunk_count", "created_at"]
    list_filter = ["status", "workspace"]
    exclude = ["raw"]
