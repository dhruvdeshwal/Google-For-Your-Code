"""
BM25 keyword search over code chunks.

Why BM25 alongside semantic search?
Semantic search (embeddings) is great for "what does this do" style queries,
but it can miss exact identifier matches — e.g. searching for the literal
function name `get_send_file_max_age` might not rank highest semantically,
but BM25 (classic keyword/TF-IDF-style search) nails exact term matches.
Combining both (Step 7: Reciprocal Rank Fusion) gives the best of each.

Storage approach:
BM25 (via rank_bm25) is not a persistent database — it's just an in-memory
index built from a list of tokenized documents. So we keep one BM25Index
per repo_id, cached in memory in this process. This means:
- BM25 index disappears if the server restarts (same limitation as Qdrant
  in-memory mode) — for now, you re-run /index to rebuild it.
- Fine for a single-developer/demo project; not meant for multi-user scale.
"""
import re

from rank_bm25 import BM25Okapi

from app.ingestion.parser import CodeChunk


def _tokenize(text: str) -> list[str]:
    """
    Simple tokenizer for code: lowercases, splits on non-alphanumeric,
    and also splits camelCase / snake_case so `getUserById` becomes
    tokens like "get", "user", "by", "id" too — improves keyword recall.
    """
    # split camelCase: getUserById -> get User By Id
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    # split snake_case / non-alphanumeric into spaces
    text = re.sub(r"[^a-zA-Z0-9]+", " ", text)
    return [t.lower() for t in text.split() if t]


class BM25Index:
    def __init__(self, chunks: list[CodeChunk]):
        self.chunks = chunks
        corpus = [_tokenize(f"{c.file_path} {c.name} {c.code}") for c in chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if self._bm25 is None:
            return []

        tokenized_query = _tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        ranked = sorted(
            zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True
        )[:top_k]

        return [
            {
                "score": float(score),
                "file_path": chunk.file_path,
                "name": chunk.name,
                "node_type": chunk.node_type,
                "lines": f"{chunk.start_line}-{chunk.end_line}",
                "code": chunk.code,
            }
            for chunk, score in ranked
            if score > 0   # drop zero-relevance results
        ]


# In-memory cache: repo_id -> BM25Index
# Rebuilt each time /index is called for that repo.
_bm25_cache: dict[str, BM25Index] = {}


def build_bm25_index(repo_id: str, chunks: list[CodeChunk]) -> None:
    _bm25_cache[repo_id] = BM25Index(chunks)


def bm25_search(repo_id: str, query: str, top_k: int = 5) -> list[dict]:
    index = _bm25_cache.get(repo_id)
    if index is None:
        return []
    return index.search(query, top_k)
