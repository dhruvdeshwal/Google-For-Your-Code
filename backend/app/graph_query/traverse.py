"""
Stores call graph edges in Postgres and provides traversal queries:
  - who_calls(callee)  -> "find_usage" style queries
  - calls_from(caller) -> "flow" style queries (what does X call)

This is what backs the deterministic graph-based answers for query
intents that vector search is bad at (Step 9 will route to these).
"""
from app.db.models import Repo, CallEdgeModel, init_db
from app.db.session import get_session
from app.ingestion.call_graph import CallEdge


def store_call_graph(repo_id: str, repo_url: str, edges: list[CallEdge]) -> int:
    """
    Wipes any existing call graph for this repo_id (re-indexing = fresh
    graph) and stores the new edges. Returns number of edges stored.
    """
    init_db()
    session = get_session()
    try:
        repo = session.query(Repo).filter_by(repo_id=repo_id).first()
        if repo is None:
            repo = Repo(repo_id=repo_id, repo_url=repo_url)
            session.add(repo)
            session.flush()
        else:
            # clear old edges for a clean re-index
            session.query(CallEdgeModel).filter_by(repo_id=repo_id).delete()

        for edge in edges:
            session.add(CallEdgeModel(
                repo_id=repo_id,
                file_path=edge.file_path,
                caller=edge.caller,
                callee=edge.callee,
                line=edge.line,
            ))

        session.commit()
        return len(edges)
    finally:
        session.close()


def who_calls(repo_id: str, callee_name: str) -> list[dict]:
    """Find every place that calls a function with this name."""
    session = get_session()
    try:
        rows = (
            session.query(CallEdgeModel)
            .filter_by(repo_id=repo_id, callee=callee_name)
            .all()
        )
        return [
            {"caller": r.caller, "file_path": r.file_path, "line": r.line}
            for r in rows
        ]
    finally:
        session.close()


def calls_from(repo_id: str, caller_name: str) -> list[dict]:
    """Find every function called BY a function with this name."""
    session = get_session()
    try:
        rows = (
            session.query(CallEdgeModel)
            .filter_by(repo_id=repo_id, caller=caller_name)
            .all()
        )
        return [
            {"callee": r.callee, "file_path": r.file_path, "line": r.line}
            for r in rows
        ]
    finally:
        session.close()
