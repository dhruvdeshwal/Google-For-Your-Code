"""
Embeds CodeChunks using HuggingFace Inference API (no local model download).
Stores vectors in Qdrant.

Model: sentence-transformers/all-MiniLM-L6-v2 (384-dim) via HF API.
No torch, no sentence-transformers package — just an HTTP call to HF.

Qdrant connection:
- QDRANT_URL empty -> in-memory (local dev/testing)
- QDRANT_URL set   -> Qdrant Cloud
"""
import uuid

import requests
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams, PayloadSchemaType

from app.config import settings
from app.ingestion.parser import CodeChunk

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_SIZE = 384
COLLECTION_NAME = "code_chunks"
HF_API_URL = (
    f"https://router.huggingface.co/hf-inference/models/"
    f"{EMBEDDING_MODEL}/pipeline/feature-extraction"
)

_client: QdrantClient | None = None


def _hf_embed(texts: list[str]) -> list[list[float]]:
    """
    Calls HF Inference API to embed a list of texts.
    Returns a list of float vectors (one per input text).
    HF feature-extraction returns shape [n_texts, seq_len, hidden] or
    [n_texts, hidden] depending on the model — MiniLM returns mean-pooled
    [n_texts, 384] directly when called via the pipeline endpoint.
    """
    headers = {
    "Authorization": f"Bearer {settings.HF_TOKEN}",
    "Content-Type": "application/json",
}
    response = requests.post(
    HF_API_URL,
    headers=headers,
    json={
        "inputs": texts,
        "options": {
            "wait_for_model": True
        },
    },
    timeout=60,
)
    response.raise_for_status()
    data = response.json()

    # HF pipeline/feature-extraction may return [n, seq, dim] (token-level)
    # or [n, dim] (sentence-level). MiniLM via this endpoint returns sentence-level.
    # Handle both just in case by mean-pooling token-level output.
    if isinstance(data[0][0], list):
        # token-level: mean pool across sequence dimension
        vectors = [
            [sum(token[d] for token in seq) / len(seq) for d in range(len(seq[0]))]
            for seq in data
        ]
    else:
        vectors = data

    return vectors


def get_qdrant_client() -> QdrantClient:
    global _client
    if _client is None:
        if settings.QDRANT_URL:
            _client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
        else:
            _client = QdrantClient(":memory:")
    return _client


def ensure_collection():
    client = get_qdrant_client()

    existing = [c.name for c in client.get_collections().collections]

    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )

    # Create payload index for repo_id (required for filtering)
    try:
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="repo_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
    except Exception:
        # Index already exists
        pass


def _chunk_to_text(chunk: CodeChunk) -> str:
    return f"File: {chunk.file_path}\nFunction/Class: {chunk.name}\n\n{chunk.code}"


# HF free tier has a rate limit — batch in groups of 32 to avoid 429s
_BATCH_SIZE = 32


def embed_and_store(repo_id: str, chunks: list[CodeChunk]) -> int:
    if not chunks:
        return 0

    ensure_collection()
    client = get_qdrant_client()

    texts = [_chunk_to_text(c) for c in chunks]

    # embed in batches to stay within HF free-tier rate limits
    all_vectors = []
    for i in range(0, len(texts), _BATCH_SIZE):
        batch = texts[i: i + _BATCH_SIZE]
        all_vectors.extend(_hf_embed(batch))

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "repo_id": repo_id,
                "file_path": chunk.file_path,
                "name": chunk.name,
                "node_type": chunk.node_type,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "code": chunk.code,
            },
        )
        for chunk, vector in zip(chunks, all_vectors)
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


def semantic_search(repo_id: str, query: str, top_k: int = 5) -> list[dict]:
    client = get_qdrant_client()
    query_vector = _hf_embed([query])[0]

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter={
            "must": [{"key": "repo_id", "match": {"value": repo_id}}]
        },
        limit=top_k,
    ).points

    return [
        {
            "score": r.score,
            "file_path": r.payload["file_path"],
            "name": r.payload["name"],
            "node_type": r.payload["node_type"],
            "lines": f"{r.payload['start_line']}-{r.payload['end_line']}",
            "code": r.payload["code"],
        }
        for r in results
    ]