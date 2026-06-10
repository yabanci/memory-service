from .db import semantic_search, keyword_search, get_active_memories
from .embedder import embed, count_tokens


def _rrf_merge(semantic: list, keyword: list, k: int = 60) -> list:
    """Reciprocal rank fusion — merges two ranked lists."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}

    for rank, row in enumerate(semantic):
        rid = row["id"]
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank + 1)
        items[rid] = row

    for rank, row in enumerate(keyword):
        rid = row["id"]
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank + 1)
        items[rid] = row

    merged = sorted(scores.keys(), key=lambda rid: scores[rid], reverse=True)
    return [(items[rid], scores[rid]) for rid in merged]


def _fmt_date(ts) -> str:
    if ts is None:
        return ""
    try:
        return str(ts)[:10]
    except Exception:
        return ""


def recall(conn, query: str, user_id: str, session_id: str, max_tokens: int) -> dict:
    q_vec = embed(query)

    semantic = semantic_search(conn, user_id, q_vec, limit=20)
    keyword  = keyword_search(conn, user_id, query, limit=10)

    merged = _rrf_merge(semantic, keyword)

    # Split by priority tier
    # Tier 1 — stable high-confidence facts (always inject first)
    tier1 = [(row, sc) for row, sc in merged if row["type"] == "fact" and float(row["confidence"]) >= 0.75]
    # Tier 2 — everything else that matched
    tier2 = [(row, sc) for row, sc in merged if (row["type"] != "fact" or float(row["confidence"]) < 0.75)]

    ordered = tier1 + tier2

    fact_lines: list[str]  = []
    other_lines: list[str] = []
    citations: list[dict]  = []
    used = 0

    header_facts = "## Known facts about this user\n"
    header_other = "\n## Relevant memories\n"

    budget = max_tokens - count_tokens(header_facts) - count_tokens(header_other)

    for row, score in ordered:
        if row["type"] == "fact":
            line = f"- {row['key']}: {row['value']}"
        elif row["type"] == "event":
            line = f"- [{_fmt_date(row['created_at'])}] {row['value']}"
        else:
            line = f"- ({row['type']}) {row['value']}"

        tokens = count_tokens(line)
        if used + tokens > budget:
            break

        if row["type"] == "fact":
            fact_lines.append(line)
        else:
            other_lines.append(line)

        used += tokens
        citations.append({
            "turn_id": row["turn_id"] or row["id"],
            "score": round(float(score), 4),
            "snippet": row["value"][:120],
        })

    if not fact_lines and not other_lines:
        return {"context": "", "citations": []}

    context = header_facts + "\n".join(fact_lines) if fact_lines else ""
    if other_lines:
        context += header_other + "\n".join(other_lines)

    return {"context": context.strip(), "citations": citations}


def search(conn, query: str, user_id: str | None, session_id: str | None, limit: int) -> list:
    if not user_id and not session_id:
        return []

    if user_id:
        q_vec = embed(query)
        semantic = semantic_search(conn, user_id, q_vec, limit=limit)
        keyword  = keyword_search(conn, user_id, query, limit=limit)
        merged   = _rrf_merge(semantic, keyword)
        rows     = [row for row, _ in merged[:limit]]
    else:
        rows = []

    return [
        {
            "content":    row["value"],
            "score":      float(row.get("score", 0.5)),
            "session_id": row["session_id"],
            "timestamp":  str(row["created_at"]),
            "metadata":   {"type": row["type"], "key": row["key"]},
        }
        for row in rows
    ]
