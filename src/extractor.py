import os
import json
import logging
from openai import OpenAI

logger = logging.getLogger(__name__)

GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")

if OPENAI_KEY:
    _client = OpenAI(api_key=OPENAI_KEY)
    _model = "gpt-4o-mini"
elif GROQ_KEY:
    _client = OpenAI(api_key=GROQ_KEY, base_url="https://api.groq.com/openai/v1")
    _model = "llama-3.3-70b-versatile"
else:
    _client = None
    _model = None

_SYSTEM = """You are a fact-extraction engine for an AI memory service.
Extract ONLY facts about the USER from the conversation. Ignore assistant facts.

Return JSON exactly:
{"facts": [
  {
    "type": "fact|preference|opinion|event",
    "key": "snake_case_key",
    "value": "concise statement",
    "confidence": 0.0-1.0,
    "contradicts_key": "existing_key_or_null"
  }
]}

Type guide:
  fact       – objective (name, location, employer, family, pet, health, age)
  preference – likes/dislikes/dietary restrictions
  opinion    – subjective views that may change over time
  event      – something that happened (past tense)

Rules:
  - Capture IMPLICIT facts: "walking Biscuit" → {key:"pet", value:"has a dog named Biscuit"}
  - Capture CORRECTIONS: "actually I meant X" → extract X with high confidence
  - Set contradicts_key when new fact supersedes an existing one by the same key
  - If no extractable facts exist, return {"facts": []}
  - Never fabricate; only extract what the conversation supports"""


def _conversation_text(messages: list) -> str:
    lines = []
    for m in messages:
        role = m.get("role", "unknown").upper()
        content = m.get("content") or ""
        if m.get("name"):
            lines.append(f"{role}[{m['name']}]: {content}")
        else:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def extract_facts(messages: list, existing_facts: list) -> list[dict]:
    if not _client:
        logger.warning("No LLM client configured — skipping extraction")
        return []

    existing_str = json.dumps(
        [{"key": f["key"], "value": f["value"]} for f in existing_facts],
        ensure_ascii=False,
    )
    conversation = _conversation_text(messages)

    user_content = f"""Existing facts about this user (for contradiction detection):
{existing_str}

Conversation to extract from:
{conversation}"""

    for attempt in range(3):
        try:
            resp = _client.chat.completions.create(
                model=_model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": user_content},
                ],
                response_format={"type": "json_object"},
                temperature=0,
            )
            raw = resp.choices[0].message.content
            data = json.loads(raw)
            facts = data.get("facts", [])
            if isinstance(facts, list):
                return [f for f in facts if isinstance(f, dict) and "key" in f and "value" in f]
        except Exception as e:
            logger.warning("Extraction attempt %d failed: %s", attempt + 1, e)

    return []
