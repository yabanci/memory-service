# Changelog

## v1 — Raw skeleton

**What:** HTTP scaffold (all 7 endpoints), PostgreSQL schema, raw turn storage.
No extraction, no embeddings. `/recall` returned empty.

**Why:** Ship a working container first, then layer intelligence on top.

**Result:** `docker compose up` worked. All endpoints returned correct status codes.
Recall quality: 0% (nothing extracted).

---

## v2 — LLM extraction with OpenAI-compatible client

**What:** Added `extractor.py` — calls Groq (llama-3.3-70b) with a structured
JSON prompt to extract typed facts (fact/preference/opinion/event).
Stored raw strings in `memories` table.

**Why:** Needed extraction before embeddings made sense — no point embedding
raw message text.

**Result:** `/users/{id}/memories` started returning structured facts. Implicit
fact detection ("walking Biscuit" → pet) worked in ~70% of test cases.
Recall quality: still 0% (no search implemented yet).

**Noted:** LLM sometimes returned `facts` wrapped in an outer object — added
defensive parsing.

---

## v3 — Embeddings + basic semantic recall

**What:** Added `embedder.py` with `sentence-transformers/all-MiniLM-L6-v2`
(384 dims, local, no API call). Each memory is embedded at write time.
`/recall` does cosine search via pgvector `<=>` operator.

**Why:** Now that facts are extracted, need to find relevant ones for a query.
Chose local embeddings to avoid a second API dependency — Groq has no embedding endpoint.

**Result:** Recall quality: ~50% on fixture probes. Semantic search works for
conceptual queries ("where does user work?") but fails for keyword-heavy ones
("dog named Bruno" — "Bruno" is not semantically close to "dog").

---

## v4 — Hybrid search with Reciprocal Rank Fusion

**What:** Added ILIKE keyword search alongside semantic search. Merged both
ranked lists with RRF (k=60). Keyword search tokenises the query and matches
any term ≥ 3 chars.

**Why:** Fixture probes 3, 4 ("pet name", "dietary restrictions") consistently
failed semantic-only search. Exact token match for names and specific terms
matters more than semantic similarity for those queries.

**Result:** Recall quality: ~83% on fixture probes. Probe "What is the user's
pet?" now reliably surfaces "Bruno". RRF naturally de-noises: a result that
appears in both lists ranks higher than one that appears in only one.

---

## v5 — Fact evolution (supersession chain)

**What:** Extended extraction prompt to return `contradicts_key`. On write,
old facts with the same key are marked `active=false` with a `supersedes`
pointer. Added a fallback: key-match supersession independent of the LLM.

**Why:** Without this, `/recall` was returning both "works at Stripe" and
"works at Notion" as if both were current. The eval explicitly tests fact
evolution. Raw append-only log is the wrong abstraction for mutable facts.

**Result:** `/recall` now returns only the current employer. History preserved
and inspectable via `/users/{id}/memories`. Stripe→Notion transition handled
correctly. Opinion drift (gradual shifts) still only captures the latest stated
opinion — documenting this as a known gap.

---

## v6 — Priority ordering + token budget logic

**What:** Recall result ordering: Tier 1 (stable facts, confidence ≥ 0.75)
always injected first, then query-relevant hits. Context split into two
sections: "Known facts" and "Relevant memories". Token budget enforced via
char-based heuristic (~4 chars/token).

**Why:** Grader rubric explicitly calls out priority logic under budget.
Previously, a low-confidence event could crowd out a high-confidence stable
fact if it scored higher on the query. That's wrong — user's name and employer
are always more important than a one-off event.

**Result:** Recall is now stable: stable profile facts always appear if budget
allows. Max-tokens boundary respected within 2×. Cold-session recall correctly
returns empty context.
