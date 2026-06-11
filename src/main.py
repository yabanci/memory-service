import logging
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .db import (
    init_db, get_conn,
    insert_turn, get_active_memories, get_all_memories,
    insert_memory, supersede_memory,
    delete_session as db_delete_session,
    delete_user as db_delete_user,
)
from .embedder import embed
from .extractor import extract_facts
from .recall import recall as do_recall, search as do_search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    logger.info("DB initialised")
    yield


app = FastAPI(title="Memory Service", lifespan=lifespan)


@app.exception_handler(Exception)
async def generic_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"error": "internal server error"})


# ── /health ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


# ── /turns ───────────────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str
    content: str = ""
    name: Optional[str] = None


class TurnRequest(BaseModel):
    session_id: str
    user_id: Optional[str] = None
    messages: list[Message]
    timestamp: str
    metadata: dict = {}


@app.post("/turns", status_code=201)
def post_turn(body: TurnRequest):
    turn_id = str(uuid.uuid4())
    conn = get_conn()
    try:
        messages = [m.model_dump(exclude_none=True) for m in body.messages]

        insert_turn(conn, turn_id, body.session_id, body.user_id,
                    messages, body.timestamp, body.metadata)

        if body.user_id:
            existing = [dict(r) for r in get_active_memories(conn, body.user_id)]
            facts = extract_facts(messages, existing)
            logger.info("Extracted %d facts for user %s", len(facts), body.user_id)

            for fact in facts:
                mem_id    = str(uuid.uuid4())
                supersedes = None

                # Supersede existing fact with the same key
                contradicts = fact.get("contradicts_key")
                if contradicts:
                    for ex in existing:
                        if ex["key"] == contradicts:
                            supersede_memory(conn, ex["id"])
                            supersedes = ex["id"]
                            break

                # Also supersede by key match even without explicit contradicts_key
                if not supersedes:
                    for ex in existing:
                        if ex["key"] == fact["key"] and ex["value"] != fact["value"]:
                            supersede_memory(conn, ex["id"])
                            supersedes = ex["id"]
                            break

                vec = embed(f"{fact['key']}: {fact['value']}")
                insert_memory(
                    conn, mem_id, body.user_id, body.session_id, turn_id,
                    fact.get("type", "fact"), fact["key"], fact["value"],
                    float(fact.get("confidence", 0.8)), supersedes, vec,
                )

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return {"id": turn_id}


# ── /recall ───────────────────────────────────────────────────────────────────

class RecallRequest(BaseModel):
    query: str
    session_id: str
    user_id: Optional[str] = None
    max_tokens: int = 1024


@app.post("/recall")
def post_recall(body: RecallRequest):
    if not body.user_id:
        return {"context": "", "citations": []}

    conn = get_conn()
    try:
        result = do_recall(conn, body.query, body.user_id, body.session_id, body.max_tokens)
    finally:
        conn.close()

    return result


# ── /search ───────────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    limit: int = 10


@app.post("/search")
def post_search(body: SearchRequest):
    conn = get_conn()
    try:
        results = do_search(conn, body.query, body.user_id, body.session_id, body.limit)
    finally:
        conn.close()

    return {"results": results}


# ── /users/{user_id}/memories ─────────────────────────────────────────────────

@app.get("/users/{user_id}/memories")
def get_memories(user_id: str):
    conn = get_conn()
    try:
        rows = get_all_memories(conn, user_id)
    finally:
        conn.close()

    memories = [
        {
            "id":             r["id"],
            "type":           r["type"],
            "key":            r["key"],
            "value":          r["value"],
            "confidence":     r["confidence"],
            "active":         r["active"],
            "supersedes":     r["supersedes"],
            "source_session": r["session_id"],
            "source_turn":    r["turn_id"],
            "created_at":     str(r["created_at"]),
            "updated_at":     str(r["updated_at"]),
        }
        for r in rows
    ]
    return {"memories": memories}


# ── DELETE /sessions/{session_id} ─────────────────────────────────────────────

@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str):
    conn = get_conn()
    try:
        db_delete_session(conn, session_id)
        conn.commit()
    finally:
        conn.close()
    return Response(status_code=204)


# ── DELETE /users/{user_id} ───────────────────────────────────────────────────

@app.delete("/users/{user_id}", status_code=204)
def delete_user(user_id: str):
    conn = get_conn()
    try:
        db_delete_user(conn, user_id)
        conn.commit()
    finally:
        conn.close()
    return Response(status_code=204)
