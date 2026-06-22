"""
Cross-encoder reranking via HuggingFace Inference API.
No local model download — just an HTTP call to HF.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
HF text-classification endpoint returns a relevance score per (query, passage) pair.
"""
import requests

from app.config import settings

RERANK_MODEL = "jina-reranker-m0"
JINA_API_URL = "https://api.jina.ai/v1/rerank"


def _jina_rerank_scores(query: str, passages: list[str]) -> list[float]:
    """
    Calls Jina AI Reranker API and returns one relevance score per passage.
    """

    headers = {
        "Authorization": f"Bearer {settings.JINA_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": passages,
        "top_n": len(passages),
    }

    response = requests.post(
        JINA_API_URL,
        headers=headers,
        json=payload,
        timeout=60,
    )

    response.raise_for_status()
    print(response.json())

    data = response.json()

    # Jina returns results sorted by relevance.
    # Create a score list in the original passage order.
    scores = [0.0] * len(passages)

    for item in data["results"]:
        scores[item["index"]] = item["relevance_score"]

    return scores


def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """
    Re-scores fused RRF candidates with the cross-encoder via HF API.
    Returns top_k candidates sorted by rerank_score descending.
    """
    if not candidates:
        return []

    passages = [c["code"] for c in candidates]

    try:
        scores = _jina_rerank_scores(query, passages)
        print(scores)
    except Exception as e:
        print(f"Jina rerank failed: {e}")
        # if HF reranking fails (rate limit, model loading, etc.),
        # fall back to returning candidates in their existing RRF order
        return [dict(c) for c in candidates[:top_k]]

    scored = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)

    return [
        {**candidate, "rerank_score": float(score)}
        for candidate, score in scored[:top_k]
    ]