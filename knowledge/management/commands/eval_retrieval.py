"""Measure retrieval quality on a labelled question set, per retriever.

Input: JSONL lines like {"question": "...", "document": "<document title>"}.
Reports recall@k (did the right document appear in the top k) and MRR (how high it ranked)
for vector-only, keyword-only and hybrid search, so changes to chunking, embeddings or fusion
are judged by numbers rather than by eyeballing a few queries.
"""

import json

from django.core.management.base import BaseCommand, CommandError

from knowledge import retrieval
from workspaces.models import Workspace


def _first_rank(titles: list[str], expected: str) -> int | None:
    return next((i for i, t in enumerate(titles, start=1) if t == expected), None)


class Command(BaseCommand):
    help = "Evaluate retrieval (recall@k, MRR) for vector, keyword and hybrid search."

    def add_arguments(self, parser):
        parser.add_argument("workspace")
        parser.add_argument("dataset")
        parser.add_argument("--k", type=int, default=5)

    def handle(self, workspace, dataset, k, **opts):
        ws = Workspace.objects.filter(slug=workspace).first()
        if ws is None:
            raise CommandError(f"No workspace {workspace!r}")
        with open(dataset) as fh:
            cases = [json.loads(line) for line in fh if line.strip()]
        if not cases:
            raise CommandError("Dataset is empty.")

        runners = {
            "vector": lambda q: [c.document.title for c, _ in retrieval.vector_search(ws, q, k)],
            "keyword": lambda q: [c.document.title for c in retrieval.keyword_search(ws, q, k)],
            "hybrid": lambda q: [h.chunk.document.title for h in retrieval.hybrid_search(ws, q, k)],
        }
        self.stdout.write(f"{'retriever':<10} recall@{k:<4} MRR")
        results = {}
        for name, run in runners.items():
            ranks = [_first_rank(run(c["question"]), c["document"]) for c in cases]
            recall = sum(r is not None for r in ranks) / len(cases)
            mrr = sum(1 / r for r in ranks if r) / len(cases)
            results[name] = {"recall": recall, "mrr": mrr}
            self.stdout.write(f"{name:<10} {recall:<11.3f} {mrr:.3f}")
        return json.dumps(results)
