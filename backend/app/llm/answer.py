"""
Generates the final natural-language answer by feeding retrieved
context (either from hybrid search or the call graph) to Groq.
"""
from app.llm.groq_client import chat
from app.llm.prompts import ANSWER_SYSTEM, answer_prompt


def format_search_results_as_context(results: list[dict]) -> str:
    """Turns reranked search results into a text block the LLM can read."""
    if not results:
        return "No relevant code found."

    blocks = []
    for r in results:
        blocks.append(
            f"File: {r['file_path']}\n"
            f"Function/Class: {r['name']} (lines {r['lines']})\n"
            f"```\n{r['code']}\n```"
        )
    return "\n\n---\n\n".join(blocks)


def format_graph_results_as_context(function_name: str, direction: str, results: list[dict]) -> str:
    """
    Turns call-graph results (who_calls/calls_from) into a text block.
    direction: "called_by" or "calls"
    """
    if not results:
        return f"No {direction} relationships found for '{function_name}' in the indexed codebase."

    label = "is called by" if direction == "called_by" else "calls"
    lines = [f"'{function_name}' {label}:"]
    for r in results:
        other_name = r.get("caller") or r.get("callee")
        lines.append(f"  - {other_name} (in {r['file_path']}, line {r['line']})")
    return "\n".join(lines)


def generate_answer(query: str, context: str) -> str:
    return chat(
        prompt=answer_prompt(query, context),
        system=ANSWER_SYSTEM,
    )
