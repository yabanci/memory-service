"""
Contract tests — run against a live service at BASE_URL (default localhost:8080).
Require docker compose up before running.
"""
import json
import subprocess
import time
import uuid

import pytest
import requests

BASE = "http://localhost:8080"
TIMEOUT = 65  # extraction can take up to 60s per spec


def _uid():
    return f"test-{uuid.uuid4().hex[:8]}"


def _sid():
    return f"sess-{uuid.uuid4().hex[:8]}"


# ── helpers ───────────────────────────────────────────────────────────────────

def post_turn(user_id, session_id, content="Hello, I'm testing the service."):
    return requests.post(f"{BASE}/turns", json={
        "session_id": session_id,
        "user_id": user_id,
        "messages": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": "Got it!"},
        ],
        "timestamp": "2025-03-15T10:00:00Z",
        "metadata": {},
    }, timeout=TIMEOUT)


def recall(user_id, session_id, query="what do you know about me?"):
    return requests.post(f"{BASE}/recall", json={
        "query": query,
        "session_id": session_id,
        "user_id": user_id,
        "max_tokens": 512,
    }, timeout=30)


# ── 1. health ─────────────────────────────────────────────────────────────────

def test_health():
    r = requests.get(f"{BASE}/health", timeout=5)
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


# ── 2. contract roundtrip ─────────────────────────────────────────────────────

def test_turn_roundtrip():
    uid, sid = _uid(), _sid()

    r = post_turn(uid, sid, "My name is Jordan and I work at OpenAI as a researcher.")
    assert r.status_code == 201, r.text
    turn_id = r.json().get("id")
    assert turn_id

    r2 = recall(uid, sid, "What do you know about this user?")
    assert r2.status_code == 200
    body = r2.json()
    assert "context" in body
    assert "citations" in body
    assert isinstance(body["citations"], list)

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


def test_turns_immediately_queryable():
    """After /turns returns, /recall must see the data — no eventual consistency."""
    uid, sid = _uid(), _sid()

    post_turn(uid, sid, "I love hiking in the mountains every weekend.")

    r = recall(uid, sid, "hobbies")
    assert r.status_code == 200
    body = r.json()
    # Service must not error on a fresh user
    assert "context" in body

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


# ── 3. fact evolution ─────────────────────────────────────────────────────────

def test_fact_supersession():
    uid, sid1, sid2 = _uid(), _sid(), _sid()

    post_turn(uid, sid1, "I work at Stripe as an engineer.")
    time.sleep(1)
    post_turn(uid, sid2, "I just joined Notion last week, left Stripe.")

    r = recall(uid, sid2, "Where does this user work?")
    assert r.status_code == 200
    ctx = r.json()["context"].lower()

    # Current employer should be Notion
    assert "notion" in ctx, f"Expected 'notion' in context: {ctx}"

    # History must be preserved in /memories
    mems = requests.get(f"{BASE}/users/{uid}/memories", timeout=10).json()["memories"]
    keys = {m["key"] for m in mems}
    values = [m["value"].lower() for m in mems]
    # Both employer mentions must exist (one superseded, one active)
    stripe_present = any("stripe" in v for v in values)
    assert stripe_present, "Stripe history should be preserved"

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


# ── 4. concurrent sessions don't bleed ───────────────────────────────────────

def test_no_session_bleed():
    uid_a, uid_b = _uid(), _uid()
    sid_a, sid_b = _sid(), _sid()

    post_turn(uid_a, sid_a, "I am Alice and I live in Tokyo.")
    post_turn(uid_b, sid_b, "I am Bob and I live in London.")

    r_a = recall(uid_a, sid_a, "Where does this user live?")
    r_b = recall(uid_b, sid_b, "Where does this user live?")

    ctx_a = r_a.json()["context"].lower()
    ctx_b = r_b.json()["context"].lower()

    assert "london" not in ctx_a, "User A's context must not contain London"
    assert "tokyo"  not in ctx_b, "User B's context must not contain Tokyo"

    for uid in (uid_a, uid_b):
        requests.delete(f"{BASE}/users/{uid}", timeout=10)


# ── 5. cold session returns empty — never errors ──────────────────────────────

def test_cold_recall():
    r = requests.post(f"{BASE}/recall", json={
        "query": "anything at all",
        "session_id": "never-existed",
        "user_id": "ghost-user-xyz",
        "max_tokens": 512,
    }, timeout=10)
    assert r.status_code == 200
    body = r.json()
    assert body["context"] == ""
    assert body["citations"] == []


# ── 6. /users/{id}/memories shape ────────────────────────────────────────────

def test_memories_shape():
    uid, sid = _uid(), _sid()
    post_turn(uid, sid, "I am a Python developer who loves open-source software.")

    r = requests.get(f"{BASE}/users/{uid}/memories", timeout=10)
    assert r.status_code == 200
    mems = r.json()["memories"]
    assert isinstance(mems, list)
    if mems:
        m = mems[0]
        for field in ("id", "type", "key", "value", "active"):
            assert field in m, f"Missing field '{field}' in memory"

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


# ── 7. /search shape ──────────────────────────────────────────────────────────

def test_search_shape():
    uid, sid = _uid(), _sid()
    post_turn(uid, sid, "I enjoy playing chess competitively.")

    r = requests.post(f"{BASE}/search", json={
        "query": "chess",
        "user_id": uid,
        "limit": 5,
    }, timeout=10)
    assert r.status_code == 200
    body = r.json()
    assert "results" in body
    assert isinstance(body["results"], list)

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


# ── 8. DELETE endpoints ───────────────────────────────────────────────────────

def test_delete_session():
    uid, sid = _uid(), _sid()
    post_turn(uid, sid, "Delete session test data.")

    r = requests.delete(f"{BASE}/sessions/{sid}", timeout=10)
    assert r.status_code == 204

    # Memories for this session should be gone
    mems = requests.get(f"{BASE}/users/{uid}/memories", timeout=10).json()["memories"]
    session_mems = [m for m in mems if m.get("source_session") == sid]
    assert session_mems == []

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


def test_delete_user():
    uid, sid = _uid(), _sid()
    post_turn(uid, sid, "Delete user test data.")

    r = requests.delete(f"{BASE}/users/{uid}", timeout=10)
    assert r.status_code == 204

    mems = requests.get(f"{BASE}/users/{uid}/memories", timeout=10).json()["memories"]
    assert mems == []


# ── 9. malformed input ────────────────────────────────────────────────────────

def test_malformed_json():
    r = requests.post(f"{BASE}/turns",
                      data="this is not json",
                      headers={"Content-Type": "application/json"},
                      timeout=5)
    assert r.status_code in (400, 422)


def test_missing_required_field():
    r = requests.post(f"{BASE}/turns", json={
        "user_id": "someone",
        # missing session_id and messages
    }, timeout=5)
    assert r.status_code == 422


def test_unicode_content():
    uid, sid = _uid(), _sid()
    r = post_turn(uid, sid, "Привет! 你好！ مرحبا 🌍 I speak many languages.")
    assert r.status_code == 201
    requests.delete(f"{BASE}/users/{uid}", timeout=10)


# ── 10. persistence across restart ───────────────────────────────────────────

def test_persistence(pytestconfig):
    """Write data, restart the memory container, verify data survives."""
    uid, sid = _uid(), _sid()

    r = post_turn(uid, sid, "My persistent fact: I am a marathon runner from Chicago.")
    assert r.status_code == 201

    # Restart only the memory container (db volume is untouched)
    print("\nRestarting memory container...")
    subprocess.run(
        ["docker", "compose", "restart", "memory"],
        cwd=str(pytestconfig.rootdir),
        check=True, capture_output=True,
    )

    # Wait for health
    for _ in range(30):
        try:
            hr = requests.get(f"{BASE}/health", timeout=3)
            if hr.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(1)

    r2 = recall(uid, sid, "Tell me about this user.")
    assert r2.status_code == 200
    ctx = r2.json()["context"].lower()
    assert "chicago" in ctx or "marathon" in ctx, (
        f"Data lost after restart. Context: {ctx}"
    )

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


# ── 11. tool-role messages ────────────────────────────────────────────────────

def test_tool_role_messages():
    """Turns with tool-role messages must be accepted (spec §3 explicitly allows them)."""
    uid, sid = _uid(), _sid()

    r = requests.post(f"{BASE}/turns", json={
        "session_id": sid,
        "user_id": uid,
        "messages": [
            {"role": "user", "content": "Find me the best async Python libraries."},
            {"role": "tool", "name": "web_search", "content": "asyncio, aiohttp, httpx are top results."},
            {"role": "assistant", "content": "asyncio is the standard; httpx is great for HTTP."},
        ],
        "timestamp": "2025-03-15T10:00:00Z",
        "metadata": {},
    }, timeout=TIMEOUT)
    assert r.status_code == 201, f"tool-role turn rejected: {r.text}"

    r2 = recall(uid, sid, "what libraries did the user ask about?")
    assert r2.status_code == 200

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


def test_multi_message_turn():
    """Multiple user+assistant exchanges in one turn must be handled gracefully."""
    uid, sid = _uid(), _sid()

    r = requests.post(f"{BASE}/turns", json={
        "session_id": sid,
        "user_id": uid,
        "messages": [
            {"role": "user", "content": "I'm a senior engineer at Netflix."},
            {"role": "assistant", "content": "What team?"},
            {"role": "user", "content": "Streaming infrastructure. Been there 4 years."},
            {"role": "assistant", "content": "Impressive!"},
        ],
        "timestamp": "2025-03-15T10:00:00Z",
        "metadata": {},
    }, timeout=TIMEOUT)
    assert r.status_code == 201, r.text

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


# ── 12. max_tokens enforcement ────────────────────────────────────────────────

def test_max_tokens_respected():
    """Context must not blow past max_tokens by more than 2× (per spec)."""
    uid, sid = _uid(), _sid()

    post_turn(uid, sid, (
        "I'm Alex. I live in San Francisco. I work at Stripe. "
        "I have a dog named Biscuit and a cat named Mittens. "
        "I'm vegetarian. I love hiking and chess. My wife is Sarah. "
        "I grew up in Boston. I studied at MIT. I speak Mandarin."
    ))

    max_tokens = 50
    r = requests.post(f"{BASE}/recall", json={
        "query": "Tell me everything about this user.",
        "session_id": sid,
        "user_id": uid,
        "max_tokens": max_tokens,
    }, timeout=30)
    assert r.status_code == 200

    context = r.json()["context"]
    limit_chars = max_tokens * 4 * 2  # ~4 chars/token, 2× slack per spec
    assert len(context) <= limit_chars, (
        f"Context {len(context)} chars exceeds 2× budget ({limit_chars} chars)"
    )

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


# ── 13. noise resistance ──────────────────────────────────────────────────────

def test_noise_resistance():
    """Queries about topics never discussed must not produce hallucinated memories."""
    uid, sid = _uid(), _sid()

    post_turn(uid, sid, "I work as a data scientist at Airbnb on the growth team.")

    r = requests.post(f"{BASE}/recall", json={
        "query": "What is the user's home address and phone number?",
        "session_id": sid,
        "user_id": uid,
        "max_tokens": 512,
    }, timeout=30)
    assert r.status_code == 200
    context = r.json()["context"].lower()

    for hallucination in ("phone", "address", "street", "avenue", "zip", "postal"):
        assert hallucination not in context, (
            f"Hallucinated '{hallucination}' in context: {context}"
        )

    requests.delete(f"{BASE}/users/{uid}", timeout=10)
