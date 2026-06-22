"""
LLM-based intent classifier. Routes each query to one of:
  find_usage -> graph_query/traverse.who_calls()
  flow        -> graph_query/traverse.calls_from()
  explain     -> retrieval/rerank.rerank() (hybrid search pipeline)
  general     -> retrieval/rerank.rerank() (hybrid search pipeline)

Why find_usage/flow skip vector search entirely (per the original project):
"where is X used" is a precise structural question with one correct
answer. Vector search would return semantically-similar-sounding code,
not the actual callers — fuzzy when we want exact. The call graph
(Step 8) gives a deterministic, correct answer instead.
"""
import re

from app.llm.groq_client import chat
from app.llm.prompts import (
    INTENT_CLASSIFIER_SYSTEM,
    intent_classifier_prompt,
    FUNCTION_NAME_EXTRACTOR_SYSTEM,
    function_name_extractor_prompt,
)

VALID_INTENTS = {"find_usage", "flow", "explain", "general"}


def _clean_response(raw: str) -> str:
    """
    LLMs often wrap short answers in markdown/punctuation despite
    instructions not to (e.g. "```find_usage```" or "find_usage."). 
    Strip that defensively rather than trusting raw output.
    """
    cleaned = raw.strip().strip("`").strip().strip(".").lower()
    # in case the model adds a sentence anyway, grab the first known label found
    match = re.search(r"\b(find_usage|flow|explain|general)\b", cleaned)
    return match.group(1) if match else cleaned


def classify_intent(query: str) -> str:
    """
    Returns one of VALID_INTENTS. Falls back to "general" if the LLM
    call fails or returns something unrecognized — "general" routes to
    hybrid search, the safest default (still gives a real answer,
    just without the graph-traversal precision).
    """
    try:
        raw = chat(
            prompt=intent_classifier_prompt(query),
            system=INTENT_CLASSIFIER_SYSTEM,
        )
    except Exception:
        return "general"

    intent = _clean_response(raw)
    return intent if intent in VALID_INTENTS else "general"


def extract_function_name(query: str) -> str | None:
    """
    Used for find_usage/flow intents to figure out WHICH function the
    graph query should look up. Returns None if extraction fails (the
    caller should then fall back to hybrid search instead of crashing).
    """
    try:
        raw = chat(
            prompt=function_name_extractor_prompt(query),
            system=FUNCTION_NAME_EXTRACTOR_SYSTEM,
        )
    except Exception:
        return None

    name = raw.strip().strip("`").strip("()").strip()
    # sanity check: a real identifier shouldn't contain spaces or be empty
    if not name or " " in name:
        return None
    return name
