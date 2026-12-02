from django.contrib import admin
from django.urls import include, path
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView

from knowledge.views import AskView, DocumentDetailView, DocumentListCreateView, SearchView

workspace_patterns = [
    path("documents/", DocumentListCreateView.as_view(), name="documents"),
    path("documents/<int:pk>/", DocumentDetailView.as_view(), name="document-detail"),
    path("search/", SearchView.as_view(), name="search"),
    path("ask/", AskView.as_view(), name="ask"),
]

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/auth/token/", TokenObtainPairView.as_view(), name="token"),
    path("api/auth/token/refresh/", TokenRefreshView.as_view(), name="token-refresh"),
    path("api/workspaces/<slug:workspace_slug>/", include(workspace_patterns)),
]
