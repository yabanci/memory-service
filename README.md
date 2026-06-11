# Memory Service

An HTTP memory layer for AI agents: ingests conversation turns, extracts structured facts, and answers recall queries that decide what context the agent sees next.

## Architecture

```
POST /turns
  │
  ├─ persist raw turn (PostgreSQL)
  ├─ LLM extraction (Groq llama-3.3-70b) → structured facts
  │    └─ detect contradictions → supersede stale facts
  └─ embed each fact (sentence-transformers all-MiniLM-L6-v2) → pgvector

POST /recall
  │
  ├─ embed query → semantic search (pgvector cosine)
  ├─ keyword search (ILIKE full-text)
  ├─ merge with Reciprocal Rank Fusion (RRF)
  ├─ priority sort: stable facts → relevant → recent
  └─ format into token-budgeted prose
```

## Backing store

**PostgreSQL 16 + pgvector** — single container, handles both relational queries (filter by user/key/active) and cosine similarity search. Avoids running a separate vector DB for a service at this scale. Named Docker volume ensures persistence across restarts.

Two tables:
- `turns` — append-only raw conversation log (source of truth, supports reindexing)
- `memories` — mutable fact graph with supersession chain

## Extraction pipeline

Each turn is sent to `llama-3.3-70b-versatile` (via Groq) with a structured extraction prompt. The LLM:
1. Identifies typed facts: `fact | preference | opinion | event`
2. Captures implicit facts ("walking Biscuit" → `pet: dog named Biscuit`)
3. Detects contradictions against existing facts and returns a `contradicts_key`
4. Returns JSON — parsed, validated, then embedded and stored

The service also does key-match supersession independently of the LLM, so even if the model misses `contradicts_key`, a fact with the same key silently supersedes the old one.

**What we miss**: gradual opinion drift (we store the latest stated opinion, not the arc). Partial extraction is possible on very long turns where the LLM truncates.

## Recall strategy

End-to-end for `POST /recall`:

1. Embed the query with `all-MiniLM-L6-v2` (local, no API call)
2. Semantic search: top-20 by cosine distance in pgvector
3. Keyword search: ILIKE on all active memories for query terms
4. Merge with **Reciprocal Rank Fusion** (k=60) — handles keyword-heavy queries like "dog named Bruno" where exact token match matters
5. Priority order under token budget:
   - **Tier 1**: `type=fact`, `confidence ≥ 0.75` — stable profile facts always come first
   - **Tier 2**: everything else matched by the search

Token counting uses a ~4 chars/token heuristic (no external dependency).

## Fact evolution

When a new fact is extracted:
1. LLM returns `contradicts_key` if it detects a contradiction
2. Service looks up any active fact with that key for this user → marks it `active=false`, sets `supersedes` pointer
3. Independently: if a new fact's `key` matches an existing active fact with a different value → also supersedes it

Old facts are **never deleted** — they remain in `memories` with `active=false`. `/recall` returns only `active=true`. `/users/{id}/memories` shows the full history including the supersession chain.

## Tradeoffs

| Optimised for | Gave up |
|---|---|
| Extraction quality (LLM-based) | Extraction latency (~3-8s per turn) |
| Hybrid recall (semantic + keyword) | Simplicity of pure vector search |
| Synchronous correctness | Throughput (no async extraction pipeline) |
| Single-container deploy | Scalability beyond ~10k memories/user |

## Failure modes

- **No LLM key**: turns are saved, extraction is skipped (warning logged). Recall returns empty.
- **Missing API keys**: service starts but logs a warning; `/recall` returns empty context.
- **Slow disk**: writes may slow; service does not crash.
- **Malformed input**: FastAPI/Pydantic returns 422. Service stays up.
- **LLM timeout**: extraction retries 3× then skips gracefully.

## Running tests

```bash
# Start the service
docker compose up -d
until curl -sf http://localhost:8080/health; do sleep 1; done

# Contract + quality tests
pip install pytest requests
pytest tests/ -v

# Or run just quality tests
pytest tests/test_recall_quality.py -v -s
```
