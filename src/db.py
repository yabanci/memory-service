import os
import json
import psycopg2
from psycopg2.extras import RealDictCursor

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://user:password@db:5432/memory")

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS turns (
    id          TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    user_id     TEXT,
    messages    JSONB NOT NULL,
    timestamp   TIMESTAMPTZ,
    metadata    JSONB DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_turns_user    ON turns(user_id);

CREATE TABLE IF NOT EXISTS memories (
    id           TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL,
    session_id   TEXT,
    turn_id      TEXT,
    type         TEXT NOT NULL,
    key          TEXT NOT NULL,
    value        TEXT NOT NULL,
    confidence   FLOAT DEFAULT 0.8,
    active       BOOLEAN DEFAULT true,
    supersedes   TEXT,
    embedding    vector(384),
    created_at   TIMESTAMPTZ DEFAULT now(),
    updated_at   TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_mem_user_active ON memories(user_id, active);
CREATE INDEX IF NOT EXISTS idx_mem_user_key    ON memories(user_id, key, active);
"""


def get_conn():
    return psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)


def init_db():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(SCHEMA)
        conn.commit()
    finally:
        conn.close()


# ── turns ────────────────────────────────────────────────────────────────────

def insert_turn(conn, turn_id, session_id, user_id, messages, timestamp, metadata):
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO turns (id, session_id, user_id, messages, timestamp, metadata)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            (turn_id, session_id, user_id,
             json.dumps(messages), timestamp, json.dumps(metadata)),
        )


# ── memories ─────────────────────────────────────────────────────────────────

def get_active_memories(conn, user_id):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, type, key, value, confidence, session_id, created_at "
            "FROM memories WHERE user_id = %s AND active = true ORDER BY created_at",
            (user_id,),
        )
        return cur.fetchall()


def get_all_memories(conn, user_id):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, type, key, value, confidence, active, supersedes, "
            "session_id, turn_id, created_at, updated_at "
            "FROM memories WHERE user_id = %s ORDER BY created_at DESC",
            (user_id,),
        )
        return cur.fetchall()


def supersede_memory(conn, memory_id):
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE memories SET active = false, updated_at = now() WHERE id = %s RETURNING id",
            (memory_id,),
        )
        return cur.fetchone()


def insert_memory(conn, mem_id, user_id, session_id, turn_id,
                  mem_type, key, value, confidence, supersedes, embedding):
    vec_str = "[" + ",".join(f"{x:.6f}" for x in embedding) + "]"
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO memories
               (id, user_id, session_id, turn_id, type, key, value,
                confidence, active, supersedes, embedding)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,true,%s,%s::vector)""",
            (mem_id, user_id, session_id, turn_id,
             mem_type, key, value, confidence, supersedes, vec_str),
        )


def semantic_search(conn, user_id, vec, limit=20):
    vec_str = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
    with conn.cursor() as cur:
        cur.execute(
            """SELECT id, type, key, value, confidence, session_id, turn_id, created_at,
                      1 - (embedding <=> %s::vector) AS score
               FROM memories
               WHERE user_id = %s AND active = true AND embedding IS NOT NULL
               ORDER BY embedding <=> %s::vector
               LIMIT %s""",
            (vec_str, user_id, vec_str, limit),
        )
        return cur.fetchall()


def keyword_search(conn, user_id, query, limit=10):
    terms = [f"%{t}%" for t in query.split() if len(t) > 2]
    if not terms:
        return []
    conditions = " OR ".join(["value ILIKE %s" for _ in terms])
    with conn.cursor() as cur:
        cur.execute(
            f"""SELECT id, type, key, value, confidence, session_id, turn_id, created_at,
                       0.5 AS score
                FROM memories
                WHERE user_id = %s AND active = true AND ({conditions})
                LIMIT %s""",
            (user_id, *terms, limit),
        )
        return cur.fetchall()


def delete_session(conn, session_id):
    with conn.cursor() as cur:
        cur.execute("DELETE FROM turns    WHERE session_id = %s", (session_id,))
        cur.execute("DELETE FROM memories WHERE session_id = %s", (session_id,))


def delete_user(conn, user_id):
    with conn.cursor() as cur:
        cur.execute("DELETE FROM turns    WHERE user_id = %s", (user_id,))
        cur.execute("DELETE FROM memories WHERE user_id = %s", (user_id,))
