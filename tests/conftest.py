import io

import pytest
from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework.test import APIClient

from config.celery import app as celery_app
from workspaces.models import Membership, Role, Workspace

celery_app.conf.task_always_eager = True

LEAVE_POLICY = """Annual Leave Policy. Every full-time employee receives twenty days of paid annual leave per
calendar year. Leave requests must be submitted in the HR portal at least two weeks in advance. Up to five unused
days may be carried over into the next year; the rest expire on 31 March. Sick leave is separate and requires a
medical certificate for absences longer than two consecutive days."""

EXPENSE_POLICY = """Travel and Expense Policy. Employees are reimbursed for economy airfare, hotel stays up to
PKR 25,000 per night, and meals up to PKR 4,000 per day. Reimbursement claims must include itemised receipts and be
filed within thirty days of the trip. Alcohol and personal entertainment are never reimbursable."""

SECURITY_POLICY = """Information Security Policy. All laptops must use full-disk encryption and lock after five
minutes of inactivity. Passwords must be at least fourteen characters and multi-factor authentication is mandatory
for email, VPN and source control. Report suspected phishing to security@company.example within one hour."""


@pytest.fixture(autouse=True)
def _clear_cache():
    cache.clear()


def member(ws, username, role):
    user = get_user_model().objects.create_user(username=username, password="pass-1234!")
    Membership.objects.create(workspace=ws, user=user, role=role)
    c = APIClient()
    c.force_authenticate(user)
    return c


@pytest.fixture
def ws(db):
    return Workspace.objects.create(name="Acme HR", slug="acme")


@pytest.fixture
def editor(ws):
    return member(ws, "editor", Role.EDITOR)


@pytest.fixture
def reader(ws):
    return member(ws, "reader", Role.MEMBER)


def upload(client, name, text, slug="acme", content_type="text/plain"):
    f = SimpleUploadedFile(name, text.encode() if isinstance(text, str) else text, content_type=content_type)
    return client.post(f"/api/workspaces/{slug}/documents/", {"file": f, "title": name.rsplit(".", 1)[0]})


@pytest.fixture
def corpus(editor):
    for name, text in [
        ("leave.txt", LEAVE_POLICY),
        ("expenses.txt", EXPENSE_POLICY),
        ("security.txt", SECURITY_POLICY),
    ]:
        assert upload(editor, name, text).status_code == 202


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid multi-page PDF with real text objects (no external library)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 11 Tf 50 750 Td ({text}) Tj ET".encode()
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        content_id = len(objs)
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        )
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for i, body in enumerate(objs, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n{body}\nendobj\n".encode())
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return out.getvalue()
