"""
Recall quality test — ingests fixture conversations and runs probe queries.
Reports a pass/fail score. Requires live service + LLM extraction.
"""
import json
import time
from pathlib import Path

import pytest
import requests

BASE    = "http://localhost:8080"
TIMEOUT = 65
ROOT    = Path(__file__).parent.parent

CONVERSATIONS = json.loads((ROOT / "fixtures" / "conversations.json").read_text())
PROBES        = json.loads((ROOT / "fixtures" / "probes.json").read_text())


@pytest.fixture(scope="module")
def ingested_user():
    uid = "quality-fixture-user"

    # Clean slate
    requests.delete(f"{BASE}/users/{uid}", timeout=10)

    # Ingest all fixture conversations
    for conv in CONVERSATIONS:
        r = requests.post(f"{BASE}/turns", json={
            "session_id": conv["session_id"],
            "user_id":    uid,
            "messages":   conv["messages"],
            "timestamp":  conv["timestamp"],
            "metadata":   {},
        }, timeout=TIMEOUT)
        assert r.status_code == 201, f"Ingest failed: {r.text}"
        time.sleep(0.5)  # Groq rate-limit headroom

    yield uid

    requests.delete(f"{BASE}/users/{uid}", timeout=10)


def test_memories_are_structured(ingested_user):
    """Memories must be structured facts, not raw message chunks."""
    r = requests.get(f"{BASE}/users/{ingested_user}/memories", timeout=10)
    assert r.status_code == 200
    mems = r.json()["memories"]

    assert len(mems) >= 3, f"Expected at least 3 extracted memories, got {len(mems)}"

    for m in mems:
        assert m["type"] in ("fact", "preference", "opinion", "event"), \
            f"Invalid type: {m['type']}"
        assert len(m["value"]) < 500, "Memory value too long — likely a raw message chunk"

    print(f"\n  Extracted {len(mems)} memories")
    for m in mems:
        flag = "✓" if m["active"] else "↩"
        print(f"  {flag} [{m['type']}] {m['key']}: {m['value']}")


def test_fact_evolution_supersession(ingested_user):
    """Stripe (session 1) should be superseded by Notion (session 2)."""
    r = requests.get(f"{BASE}/users/{ingested_user}/memories", timeout=10)
    mems = r.json()["memories"]

    employer_mems = [m for m in mems if m["key"] in ("employment", "employer", "job", "work", "company")]
    active = [m for m in employer_mems if m["active"]]
    inactive = [m for m in employer_mems if not m["active"]]

    print(f"\n  Active employer facts:   {[m['value'] for m in active]}")
    print(f"  Inactive employer facts: {[m['value'] for m in inactive]}")

    active_values = " ".join(m["value"].lower() for m in active)
    all_values    = " ".join(m["value"].lower() for m in mems)

    assert "notion" in active_values, "Notion should be the active employer"
    assert "stripe" in all_values,    "Stripe history should be preserved"


def test_recall_probe_queries(ingested_user):
    """Run probe queries and check expected keywords appear in recall context."""
    passed = 0
    failed = []

    for probe in PROBES:
        r = requests.post(f"{BASE}/recall", json={
            "query":      probe["query"],
            "session_id": "probe-session",
            "user_id":    ingested_user,
            "max_tokens": 1024,
        }, timeout=30)

        assert r.status_code == 200
        ctx = r.json()["context"].lower()

        expected = probe.get("expected_keywords", [])
        not_expected = probe.get("not_expected", [])

        found_expected = [kw for kw in expected if kw.lower() in ctx]
        found_bad      = [kw for kw in not_expected if kw.lower() in ctx]

        ok = len(found_expected) >= max(1, len(expected) // 2) and not found_bad

        if ok:
            passed += 1
            print(f"\n  ✓ '{probe['query']}'")
        else:
            failed.append(probe["query"])
            print(f"\n  ✗ '{probe['query']}'")
            print(f"    Expected:     {expected}")
            print(f"    Found:        {found_expected}")
            print(f"    Context peek: {ctx[:200]}")

    score = passed / len(PROBES)
    print(f"\n  Recall quality: {passed}/{len(PROBES)} = {score:.0%}")

    assert score >= 0.5, f"Recall quality too low: {score:.0%} ({failed})"


def test_multi_hop_recall(ingested_user):
    """
    Multi-hop: connect pet name to city — requires two separate memories.
    Fixture user has dog 'Bruno' (session 1) and lives in SF (session 2).
    Query must surface both without them appearing in the same sentence.
    """
    r = requests.post(f"{BASE}/recall", json={
        "query": "What city does the user with the dog named Bruno live in?",
        "session_id": "probe-multihop",
        "user_id":    ingested_user,
        "max_tokens": 1024,
    }, timeout=30)
    assert r.status_code == 200

    ctx = r.json()["context"].lower()
    print(f"\n  Multi-hop context: {ctx[:400]}")

    assert "bruno" in ctx or "dog" in ctx, "Pet memory missing from multi-hop result"
    assert "san francisco" in ctx or "francisco" in ctx, (
        f"Location memory missing from multi-hop result.\nContext: {ctx}"
    )
