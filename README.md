# sanad

**Ask questions over your team's documents and get answers that cite their sources.** It is a RAG (retrieval-augmented generation) API built with Django, PostgreSQL + **pgvector**, Celery and Claude.

*Sanad* (سند) means a source or an authority. Every answer points back to the exact passage, and page, it came from, and the system refuses to answer rather than guess.

```mermaid
flowchart LR
  U[Upload PDF / txt / md] --> API[Django REST API]
  API -- dedupe by SHA-256 --> DB[(Postgres)]
  API -- on commit --> W[Celery worker]
  W -- extract → chunk → embed --> DB
  Q[Question] --> API
  API --> V[pgvector HNSW<br/>cosine search]
  API --> K[Postgres full-text<br/>websearch_to_tsquery]
  V & K --> F[Reciprocal Rank Fusion]
  F -- top-k numbered sources --> C[Claude]
  C --> X[Citation validator]
  X --> A[Answer + citations<br/>+ grounded flag]
```

## How it keeps answers honest

1. **Hybrid retrieval.** Vector search (pgvector, HNSW index, cosine) catches paraphrases. Postgres full-text search catches exact terms that embeddings blur, such as names, error codes and clause numbers. The two ranked lists are merged with **Reciprocal Rank Fusion**, which uses ranks only, so cosine distances and `ts_rank` scores never have to be calibrated against each other. A chunk both retrievers agree on rises to the top.
2. **No retrieval, no model call.** If nothing clears the relevance bar, the API answers "I couldn't find that in the documents" without calling the LLM.
3. **Strict grounding prompt.** Claude gets numbered `<source>` blocks and must cite every claim as `[n]`. Outside knowledge is not allowed, and conflicting sources must be called out.
4. **Citation validation.** Citations to sources that were never provided (`[9]` when only 6 were given) are stripped. Answers with no valid citation come back with `"grounded": false`, so clients can flag them.
5. **Measurable retrieval.** `python manage.py eval_retrieval <workspace> questions.jsonl --k 5` reports **recall@k and MRR** for vector-only, keyword-only and hybrid search side by side. Changes to chunking or embeddings are judged by numbers, not by eyeballing a few queries.

## Engineering details

- **Ingestion pipeline** (`knowledge/tasks.py`): Celery task, enqueued on `transaction.on_commit`. It extracts per page with pypdf (so citations carry page numbers), chunks with overlapping word windows (180 words, 40 overlap) and embeds in batches. Postgres computes the `tsvector` itself, so indexing and querying use the same stemmer. The task is idempotent: re-running it replaces a document's chunks. Failures are stored on the document (`status: failed`, `error`) instead of disappearing into worker logs.
- **Deduplication**: uploads are SHA-256 hashed with a unique constraint per workspace, so the same file is never embedded or paid for twice. A concurrent duplicate upload is caught by the constraint (`IntegrityError` → existing document).
- **Claude integration** (`knowledge/generation.py`): the official Anthropic SDK with `claude-opus-5-5` and explicit `effort`, the stable system prompt marked with `cache_control` so it's cached across questions, **server-side refusal fallbacks** so a safety decline re-runs on a fallback model in the same call, `stop_reason == "refusal"` handled, and typed SDK errors mapped to `503`. Without an API key the API falls back to extractive answers, so the whole stack runs offline.
- **Pluggable embeddings**: `voyage` (Voyage AI, semantic) or `hashing` (deterministic feature hashing, offline, the default for tests and demos). Both go through one interface, so the pipeline doesn't change.
- **Multi-tenant**: workspaces with `member` (search/ask) and `editor` (upload/delete) roles. Chunks are filtered by workspace in SQL, and non-members get 404.
- **Ops**: JWT auth, per-user throttling on `/ask` (DRF scoped throttle backed by Redis), and OpenTelemetry tracing (enabled by `OTEL_EXPORTER_OTLP_ENDPOINT`) with `rag.retrieve` and `rag.generate` spans that record hit counts and the model, so a slow answer can be blamed on search or on the LLM.

## API

| Method | Path | Role |
|---|---|---|
| POST | `/api/auth/token/` | — |
| GET / POST (multipart `file`, `title`) | `/api/workspaces/{slug}/documents/` | member / editor |
| GET / DELETE | `/api/workspaces/{slug}/documents/{id}/` | member / editor |
| POST `{"query", "k"?, "document_ids"?}` | `/api/workspaces/{slug}/search/` | member |
| POST `{"question", "document_ids"?}` | `/api/workspaces/{slug}/ask/` | member |

```json
POST /api/workspaces/acme/ask/  {"question": "Can I carry unused leave into next year?"}

{
  "answer": "Yes, up to five unused days carry over; the rest expire on 31 March [1].",
  "grounded": true,
  "model": "claude-opus-5-5",
  "citations": [{"source": 1, "title": "Leave Policy", "page": 2, "matched_by": ["keyword", "vector"], "text": "..."}]
}
```

## Tests

18 tests against real PostgreSQL + pgvector, including:
- chunk overlap math, PDF page tracking (with a PDF generated in the test), dedupe, failed-ingest reporting
- hybrid search ranking, workspace isolation, and RRF behaviour
- citation validation, ungrounded flagging, abstaining without a model call
- the exact shape of the Claude request (model, fallbacks, prompt caching, source formatting), refusal handling, and rate-limit → 503
- the retrieval eval command

```bash
docker run -d -p 5432:5432 -e POSTGRES_USER=sanad -e POSTGRES_PASSWORD=sanad pgvector/pgvector:pg16
pip install -r requirements-dev.txt && pytest
```

## Run it

```bash
ANTHROPIC_API_KEY=sk-ant-... docker compose up --build   # omit the key for extractive (no-LLM) answers
```

## Stack

Python 3.12 · Django 5.1 · DRF · PostgreSQL 16 + pgvector (HNSW) · Postgres full-text search · Celery · Redis · Anthropic Claude API · Voyage AI (optional) · OpenTelemetry · Docker · GitHub Actions
