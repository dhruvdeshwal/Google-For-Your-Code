"""
Reciprocal Rank Fusion (RRF) — merges two ranked result lists into one.

Why RRF instead of just averaging scores?
Semantic search scores (cosine similarity, ~0-1) and BM25 scores
(unbounded, e.g. 0-20+) live on completely different scales, so you can't
just add them together meaningfully. RRF sidesteps this entirely by only
using each item's *rank position* (1st, 2nd, 3rd...) in each list, not
its raw score. That makes it scale-invariant and simple.

Formula per item, per list it appears in:
    score = 1 / (k + rank)
where rank is 1-indexed position, and k is a small constant (60 is the
standard default from the original RRF paper) that dampens the effect of
very high ranks at the top of each list.

An item's final fused score = sum of its RRF scores across both lists.
Items found in BOTH lists naturally get a higher combined score —
exactly the signal we want.
"""

RRF_K = 60  # standard default from the original RRF paper


def _chunk_key(result: dict) -> tuple:
    """
    Unique identity for a chunk so we can match the same chunk across
    the semantic and BM25 result lists (they come from different
    sources/datatypes, so we key on file_path + name + lines).
    """
    return (result["file_path"], result["name"], result["lines"])


def reciprocal_rank_fusion(
    semantic_results: list[dict],
    bm25_results: list[dict],
    top_k: int = 5,
    k: int = RRF_K,
) -> list[dict]:
    """
    Merges semantic_results and bm25_results (each a list of dicts as
    returned by semantic_search()/bm25_search()) into one fused ranking.

    Returns the top_k merged results, each annotated with:
      - rrf_score: the fused score (higher = better)
      - found_in: which list(s) it appeared in, e.g. ["semantic", "bm25"]
    """
    scores: dict[tuple, float] = {}
    found_in: dict[tuple, set[str]] = {}
    chunk_data: dict[tuple, dict] = {}

    for rank, result in enumerate(semantic_results, start=1):
        key = _chunk_key(result)
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        found_in.setdefault(key, set()).add("semantic")
        chunk_data[key] = result

    for rank, result in enumerate(bm25_results, start=1):
        key = _chunk_key(result)
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        found_in.setdefault(key, set()).add("bm25")
        chunk_data.setdefault(key, result)  # keep first-seen payload

    ranked_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)

    fused = []
    for key in ranked_keys[:top_k]:
        item = dict(chunk_data[key])
        item["rrf_score"] = round(scores[key], 5)
        item["found_in"] = sorted(found_in[key])
        fused.append(item)

    return fused
