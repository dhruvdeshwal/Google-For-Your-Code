"""
Embeds CodeChunks with Sentence-Transformers and stores them in Qdrant.

Model: all-MiniLM-L6-v2 (384-dim, fast, good enough for code-as-text).
You can swap to a code-specific model later (e.g. jinaai/jina-embeddings-v2-base-code)
without changing anything else in this file except MODEL_NAME + VECTOR_SIZE.

Qdrant connection:
- If settings.QDRANT_URL is empty -> uses local in-memory Qdrant (good for
  testing without a cloud account; data is lost when the process stops).
- Once you create a Qdrant Cloud cluster, just fill QDRANT_URL + QDRANT_API_KEY
  in your .env — no code changes needed.
"""
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams,PayloadSchemaType
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.ingestion.parser import CodeChunk

MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_SIZE = 384
COLLECTION_NAME = "code_chunks"

_model: SentenceTransformer | None = None
_client: QdrantClient | None = None


def get_model() -> SentenceTransformer:
    """Loads the embedding model once and reuses it (loading takes a few seconds)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME, token=settings.HF_TOKEN or None)
    return _model


def get_qdrant_client() -> QdrantClient:
    global _client
    if _client is None:
        if settings.QDRANT_URL:
            _client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
        else:
            # local in-memory fallback for testing before you have a Qdrant Cloud cluster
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
    """
    What we actually embed. We prepend file path + function name so the
    embedding captures context, not just raw code.
    """
    return f"File: {chunk.file_path}\nFunction/Class: {chunk.name}\n\n{chunk.code}"


def embed_and_store(repo_id: str, chunks: list[CodeChunk]) -> int:
    """
    Embeds a list of CodeChunks and upserts them into Qdrant.
    repo_id is used to namespace/filter chunks per repo (stored as payload field).
    Returns the number of chunks stored.
    """
    if not chunks:
        return 0

    ensure_collection()
    model = get_model()
    client = get_qdrant_client()

    texts = [_chunk_to_text(c) for c in chunks]
    vectors = model.encode(texts, show_progress_bar=False).tolist()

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
        for chunk, vector in zip(chunks, vectors)
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


def semantic_search(repo_id: str, query: str, top_k: int = 5) -> list[dict]:
    """
    Embeds a query and returns the top_k most similar chunks for a given repo.
    """
    model = get_model()
    client = get_qdrant_client()
    query_vector = model.encode(query).tolist()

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
