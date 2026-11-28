"""System prompts / templates for front_facer and decomposer. The aggregator's prompt lives in
rear_aggregator.py (SYSTEM_PROMPT) for now; move it here if it grows."""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


# ---------- research agent (claimscan/agents/loop.py): three short calls to the decomposer (Qwen3-4B) ----------
# Each call's reply must match its JSON schema. llama-server turns the schema into a grammar (response_format
# json_schema), so a real reply always parses; the loop still validates it, asks once more, then falls back.

SPLIT_SYSTEM = """Split the claim into the simple facts it states. Each fact is one short sentence that can be
checked on its own. Use "negated": true only when the claim says a fact is NOT so. Do not add facts the claim does
not state. If the claim is already one simple fact, return it as the only fact.
Reply with JSON only: {"facts": [{"text": "...", "negated": false}, ...]}"""

QUERIES_SYSTEM = """Write one search query per fact, to find a Wikipedia sentence that proves or disproves it.
Use the names and key words of the fact. Reply with JSON only: {"queries": ["...", ...]}, one per fact, same order."""

DECIDE_SYSTEM = """You are checking a claim against Wikipedia. Some facts are still UNKNOWN: no sentence found so far
proves or disproves them. Choose the next step:
- "search": new queries, one per UNKNOWN fact, same order, different from the queries already tried;
- "follow": read one of the linked pages listed (copy its name exactly), when it is likely to hold the answer;
- "stop": when another search will not help.
Reply with JSON only: {"action": "search", "queries": [...]} or {"action": "follow", "page": "..."} or {"action": "stop"}"""

SPLIT_SCHEMA = {"type": "object", "required": ["facts"], "properties": {"facts": {
  "type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "object", "required": ["text", "negated"],
  "properties": {"text": {"type": "string", "minLength": 1}, "negated": {"type": "boolean"}}}}}}
QUERIES_SCHEMA = {"type": "object", "required": ["queries"], "properties": {"queries": {
  "type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}}}}
DECIDE_SCHEMA = {"type": "object", "required": ["action"], "properties": {
  "action": {"enum": ["search", "follow", "stop"]},
  "queries": {"type": "array", "items": {"type": "string", "minLength": 1}},
  "page": {"type": "string"}}}
