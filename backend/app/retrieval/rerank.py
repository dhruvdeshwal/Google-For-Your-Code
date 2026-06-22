"""
Cross-encoder reranking — the final precision pass on the fused RRF results.

Why this step exists:
Embedding search (Step 4) encodes the query and each chunk SEPARATELY,
then compares vectors with cosine similarity. This is fast (works on
thousands of chunks) but loses nuance — e.g. it can't tell that
"how does auth work" and "remove authentication" are about the same
topic but opposite intent.

A cross-encoder instead feeds (query, chunk) together into one model in
a single forward pass, so it can directly reason about how well they
match. This is much more accurate but far slower — way too slow to run
on an entire codebase. So the pipeline is:

  1. Hybrid search (semantic + BM25 + RRF) -> cheap, broad, gets top ~10-15
  2. Cross-encoder reranks just those ~10-15 -> expensive but precise, final top-k

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (same family used in the
original project's resume bullet — small, fast, well-proven for this).
"""
from sentence_transformers import CrossEncoder

from app.config import settings

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(MODEL_NAME, token=settings.HF_TOKEN or None)
    return _reranker


def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """
    Takes the fused RRF candidates (already a short list, ~10-15 items)
    and re-scores them with the cross-encoder. Returns the top_k, each
    annotated with a 'rerank_score'.

    candidates: list of dicts as returned by reciprocal_rank_fusion(),
    each must have a "code" field (the text we score against the query).
    """
    if not candidates:
        return []

    model = get_reranker()
    pairs = [(query, c["code"]) for c in candidates]
    scores = model.predict(pairs)

    scored = list(zip(candidates, scores))
    scored.sort(key=lambda pair: pair[1], reverse=True)

    reranked = []
    for candidate, score in scored[:top_k]:
        item = dict(candidate)
        item["rerank_score"] = float(score)
        reranked.append(item)

    return reranked
