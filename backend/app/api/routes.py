from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.ingestion.clone_repo import clone_repo, list_source_files
from app.ingestion.parser import parse_file
from app.ingestion.call_graph import extract_calls
from app.retrieval.embed import embed_and_store, semantic_search
from app.retrieval.bm25_search import build_bm25_index, bm25_search
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.rerank import rerank
from app.graph_query.traverse import store_call_graph, who_calls, calls_from
from app.routing.intent_classifier import classify_intent, extract_function_name
from app.llm.answer import (
    format_search_results_as_context,
    format_graph_results_as_context,
    generate_answer,
)

router = APIRouter()


class IndexRequest(BaseModel):
    repo_url: str


@router.post("/index")
def index_repo(req: IndexRequest):
    """
    Full ingestion pipeline:
    1. Clone the repo
    2. List supported source files
    3. Parse each file into function/class chunks (Tree-sitter) -> embed + store in Qdrant + BM25
    4. Extract function CALLS from each file -> store caller/callee graph in DB (Step 8)
    """
    try:
        repo_path = clone_repo(req.repo_url)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))

    files = list_source_files(repo_path)

    all_chunks = []
    all_call_edges = []
    for rel_path in files:
        all_chunks.extend(parse_file(repo_path, rel_path))
        all_call_edges.extend(extract_calls(repo_path, rel_path))

    repo_id = repo_path  # local_path doubles as a stable repo identifier for now
    stored_count = embed_and_store(repo_id, all_chunks)
    build_bm25_index(repo_id, all_chunks)
    edge_count = store_call_graph(repo_id, req.repo_url, all_call_edges)

    return {
        "repo_url": req.repo_url,
        "repo_id": repo_id,
        "file_count": len(files),
        "chunk_count": len(all_chunks),
        "stored_count": stored_count,
        "call_edge_count": edge_count,
    }


class QueryRequest(BaseModel):
    repo_id: str    # value returned as "repo_id" from /index
    query: str


@router.post("/query")
def query_repo(req: QueryRequest):
    """
    THE main endpoint — ties together every step so far:

    1. Classify intent (find_usage / flow / explain / general)
    2a. find_usage/flow -> extract function name -> deterministic graph lookup
    2b. explain/general -> hybrid search + rerank
    3. Format whichever result set as context
    4. Ask Groq to generate the final natural-language answer

    Always returns an "intent" field so the frontend can show the user
    which routing path was taken (nice transparency touch for a demo).
    """
    intent = classify_intent(req.query)

    if intent in ("find_usage", "flow"):
        function_name = extract_function_name(req.query)

        if function_name is None:
            # extraction failed -> fall back to hybrid search instead of
            # erroring out, so the user still gets SOME answer
            intent = "general"
        else:
            if intent == "find_usage":
                graph_results = who_calls(req.repo_id, function_name)
                context = format_graph_results_as_context(function_name, "called_by", graph_results)
            else:  # flow
                graph_results = calls_from(req.repo_id, function_name)
                context = format_graph_results_as_context(function_name, "calls", graph_results)

            answer = generate_answer(req.query, context)
            return {
                "query": req.query,
                "intent": intent,
                "function_name": function_name,
                "context": context,
                "answer": answer,
            }

    # explain / general (or find_usage/flow that fell back)
    fetch_k = 10
    shortlist_k = 15
    semantic_results = semantic_search(req.repo_id, req.query, fetch_k)
    bm25_results = bm25_search(req.repo_id, req.query, fetch_k)
    fused = reciprocal_rank_fusion(semantic_results, bm25_results, top_k=shortlist_k)
    top_results = rerank(req.query, fused, top_k=5)

    context = format_search_results_as_context(top_results)
    answer = generate_answer(req.query, context)

    return {
        "query": req.query,
        "intent": intent,
        "context": context,
        "answer": answer,
        "sources": [
            {"file_path": r["file_path"], "name": r["name"], "lines": r["lines"]}
            for r in top_results
        ],
    }


class SearchRequest(BaseModel):
    repo_id: str    # value returned as "repo_id" from /index
    query: str
    top_k: int = 5


@router.post("/search")
def search(req: SearchRequest):
    """
    Step 4 sanity check: semantic-only search (no BM25/fusion/rerank yet —
    those come in later steps). Lets us confirm embeddings + Qdrant work
    end to end before adding the rest of the hybrid pipeline.
    """
    results = semantic_search(req.repo_id, req.query, req.top_k)
    return {
        "query": req.query,
        "result_count": len(results),
        "results": results,
    }


@router.post("/search/bm25")
def search_bm25(req: SearchRequest):
    """
    Step 5 sanity check: BM25-only keyword search, isolated from semantic
    search, so we can visually compare the two before fusing them (Step 7).
    """
    results = bm25_search(req.repo_id, req.query, req.top_k)
    return {
        "query": req.query,
        "result_count": len(results),
        "results": results,
    }


@router.post("/search/hybrid")
def search_hybrid(req: SearchRequest):
    """
    Step 6: the real hybrid search. Runs semantic + BM25 in parallel
    (conceptually), merges them with Reciprocal Rank Fusion. This is
    what /query will actually use once the LLM-answering layer is added.

    Note: we over-fetch (top_k * 3) from each individual method before
    fusing, so RRF has enough candidates to find true overlaps — if we
    only fetched top_k=5 from each, we'd often miss items that rank,
    say, 6th semantically but 2nd in BM25.
    """
    fetch_k = max(req.top_k * 3, 10)
    semantic_results = semantic_search(req.repo_id, req.query, fetch_k)
    bm25_results = bm25_search(req.repo_id, req.query, fetch_k)

    fused = reciprocal_rank_fusion(semantic_results, bm25_results, top_k=req.top_k)

    return {
        "query": req.query,
        "result_count": len(fused),
        "results": fused,
    }


@router.post("/search/reranked")
def search_reranked(req: SearchRequest):
    """
    Step 7: the COMPLETE retrieval pipeline — this is the one /query
    will actually call.

    Pipeline: semantic + BM25 -> RRF fusion (broad shortlist, ~15) ->
    cross-encoder rerank (precise final top-k).

    We fetch a larger shortlist (15) from the fusion step than the final
    top_k the user asked for, since reranking might reorder things —
    we want the cross-encoder choosing from enough real candidates.
    """
    fetch_k = max(req.top_k * 3, 10)
    shortlist_k = 15

    semantic_results = semantic_search(req.repo_id, req.query, fetch_k)
    bm25_results = bm25_search(req.repo_id, req.query, fetch_k)
    fused = reciprocal_rank_fusion(semantic_results, bm25_results, top_k=shortlist_k)

    final = rerank(req.query, fused, top_k=req.top_k)

    return {
        "query": req.query,
        "result_count": len(final),
        "results": final,
    }


class GraphQueryRequest(BaseModel):
    repo_id: str
    function_name: str


@router.post("/graph/who-calls")
def graph_who_calls(req: GraphQueryRequest):
    """
    Step 8 sanity check: deterministic 'who calls X' lookup via the
    Postgres/SQLite call graph — NOT vector search. This is what
    find_usage-type queries will route to once Step 9 (intent routing)
    is built.
    """
    results = who_calls(req.repo_id, req.function_name)
    return {
        "function_name": req.function_name,
        "called_by_count": len(results),
        "called_by": results,
    }


@router.post("/graph/calls-from")
def graph_calls_from(req: GraphQueryRequest):
    """
    Step 8 sanity check: deterministic 'what does X call' lookup —
    the reverse direction of who-calls. Backs flow-type queries.
    """
    results = calls_from(req.repo_id, req.function_name)
    return {
        "function_name": req.function_name,
        "calls_count": len(results),
        "calls": results,
    }
class ClassifyRequest(BaseModel):
    query: str


@router.post("/debug/classify-intent")
def debug_classify_intent(req: ClassifyRequest):
    """
    Step 9 sanity check: see how the LLM classifies a query before
    wiring up full routing in /query (next step).
    """
    intent = classify_intent(req.query)
    return {"query": req.query, "intent": intent}


class ParseFileRequest(BaseModel):
    local_path: str       # value of "local_path"/"repo_id" returned by /index
    file_path: str         # one relative path from the "files" list


@router.post("/debug/parse-file")
def debug_parse_file(req: ParseFileRequest):
    """
    DEBUG-ONLY endpoint (Step 3 sanity check).
    Parses a single already-cloned file and returns the chunks
    (functions/classes) Tree-sitter found in it.
    """
    chunks = parse_file(req.local_path, req.file_path)
    return {
        "file_path": req.file_path,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "name": c.name,
                "type": c.node_type,
                "lines": f"{c.start_line}-{c.end_line}",
                "code_preview": c.code[:200],
            }
            for c in chunks
        ],
    }
