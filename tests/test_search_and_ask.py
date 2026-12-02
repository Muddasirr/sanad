import json
from unittest import mock

import anthropic
import httpx2
import pytest
from django.core.management import call_command

from knowledge import generation
from knowledge.generation import NOT_FOUND, ClaudeGenerator

from .conftest import member, upload

pytestmark = pytest.mark.django_db(transaction=True)


class FakeGenerator:
    model = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def generate(self, question, hits):
        self.calls.append((question, hits))
        return self.reply


def search(client, query, **extra):
    return client.post("/api/workspaces/acme/search/", {"query": query, **extra}, format="json").json()["results"]


def test_hybrid_search_finds_the_right_document(corpus, reader):
    assert search(reader, "how many days of annual leave")[0]["title"] == "leave"
    assert search(reader, "hotel reimbursement per night")[0]["title"] == "expenses"
    top = search(reader, "multi-factor authentication VPN")[0]
    assert top["title"] == "security" and set(top["matched_by"]) == {"keyword", "vector"}


def test_search_respects_workspace_boundaries(corpus):
    from workspaces.models import Role, Workspace

    other = member(Workspace.objects.create(name="Other", slug="other"), "o", Role.EDITOR)
    upload(other, "secret.txt", "Project Falcon launch date is the ninth of June.", slug="other")
    reader = member(Workspace.objects.get(slug="acme"), "r2", Role.MEMBER)
    assert all(r["title"] != "secret" for r in search(reader, "Project Falcon launch date"))


def test_ask_returns_validated_citations(corpus, reader):
    fake = FakeGenerator("You get twenty days of paid leave [1]. Unused days expire in March [1][9].")
    with mock.patch.object(generation, "get_generator", return_value=fake):
        body = reader.post("/api/workspaces/acme/ask/", {"question": "How much annual leave?"}, format="json").json()
    assert "[9]" not in body["answer"]  # citation to a source that was never provided is stripped
    assert body["grounded"] is True
    assert [c["source"] for c in body["citations"]] == [1] and body["citations"][0]["title"] == "leave"


def test_ungrounded_answers_are_flagged(corpus, reader):
    with mock.patch.object(generation, "get_generator", return_value=FakeGenerator("Probably 25 days.")):
        body = reader.post("/api/workspaces/acme/ask/", {"question": "annual leave days"}, format="json").json()
    assert body["grounded"] is False and body["citations"] == []


def test_abstains_without_calling_the_model_when_nothing_matches(corpus, reader):
    fake = FakeGenerator("should not be called")
    with mock.patch.object(generation, "get_generator", return_value=fake):
        body = reader.post("/api/workspaces/acme/ask/", {"question": "zebra quantum giraffe"}, format="json").json()
    assert body["answer"] == NOT_FOUND and body["model"] == "none" and fake.calls == []


def _claude_with(create):
    with mock.patch("anthropic.Anthropic"):
        gen = ClaudeGenerator()
    gen.client.beta.messages.create = create
    return gen


def test_claude_generator_request_shape(corpus, settings):
    from knowledge.retrieval import hybrid_search
    from workspaces.models import Workspace

    hits = hybrid_search(Workspace.objects.get(slug="acme"), "annual leave carry over")
    reply = mock.Mock(stop_reason="end_turn", content=[mock.Mock(type="text", text="Five days carry over [1].")])
    create = mock.Mock(return_value=reply)
    text = _claude_with(create).generate("Can I carry leave over?", hits)

    assert text == "Five days carry over [1]."
    kwargs = create.call_args.kwargs
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kwargs["betas"]
    assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert '<source id="1" title="leave">' in kwargs["messages"][0]["content"]


def test_claude_refusal_becomes_abstention(corpus):
    reply = mock.Mock(stop_reason="refusal", content=[])
    assert _claude_with(mock.Mock(return_value=reply)).generate("q", []) == NOT_FOUND


def test_claude_rate_limit_surfaces_as_503(corpus, reader):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.RateLimitError("slow down", response=httpx2.Response(429, request=request), body=None)
    gen = _claude_with(mock.Mock(side_effect=err))
    with mock.patch.object(generation, "get_generator", return_value=gen):
        resp = reader.post("/api/workspaces/acme/ask/", {"question": "annual leave"}, format="json")
    assert resp.status_code == 503


def test_eval_command_reports_recall_and_mrr(corpus, tmp_path, capsys):
    dataset = tmp_path / "eval.jsonl"
    cases = [
        {"question": "how many paid leave days per year", "document": "leave"},
        {"question": "meal allowance per day", "document": "expenses"},
        {"question": "laptop disk encryption", "document": "security"},
    ]
    dataset.write_text("\n".join(json.dumps(c) for c in cases))
    result = json.loads(call_command("eval_retrieval", "acme", str(dataset), k=3))
    assert result["hybrid"]["recall"] == 1.0 and result["hybrid"]["mrr"] > 0.9
