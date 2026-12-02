from rest_framework.exceptions import NotFound
from rest_framework.permissions import BasePermission

from .models import Membership, Role


class WorkspaceRole(BasePermission):
    """Resolves ``workspace_slug`` and enforces ``view.required_roles`` per method.
    Non-members get 404 so workspace names can't be probed."""

    def has_permission(self, request, view):
        if not (request.user and request.user.is_authenticated):
            return False
        m = (
            Membership.objects.select_related("workspace")
            .filter(workspace__slug=view.kwargs.get("workspace_slug"), user=request.user)
            .first()
        )
        if m is None:
            raise NotFound("Workspace not found.")
        request.workspace = m.workspace
        return m.role >= getattr(view, "required_roles", {}).get(request.method, Role.MEMBER)
