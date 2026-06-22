"""
SQLAlchemy models. Three tables:
  - repos: one row per indexed repo
  - call_edges: caller -> callee relationships (the call graph)
  - query_history: NOT used — history is stored in the browser
    (localStorage) per your earlier decision, not here. Table omitted.

Using DATABASE_URL from settings. Works with Postgres (Neon/Supabase) in
prod. For local dev before you have a Postgres URL, falls back to a local
SQLite file so this is testable without any cloud account.
"""
from datetime import datetime, timezone

from sqlalchemy import (
    Column, Integer, String, DateTime, ForeignKey, create_engine, Index
)
from sqlalchemy.orm import declarative_base, relationship

from app.config import settings

Base = declarative_base()


class Repo(Base):
    __tablename__ = "repos"

    id = Column(Integer, primary_key=True)
    repo_id = Column(String, unique=True, nullable=False)   # local_path, e.g. repos_tmp/pallets__flask
    repo_url = Column(String, nullable=False)
    indexed_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    call_edges = relationship("CallEdgeModel", back_populates="repo", cascade="all, delete-orphan")


class CallEdgeModel(Base):
    __tablename__ = "call_edges"

    id = Column(Integer, primary_key=True)
    repo_id = Column(String, ForeignKey("repos.repo_id"), nullable=False)
    file_path = Column(String, nullable=False)
    caller = Column(String, nullable=False)
    callee = Column(String, nullable=False)
    line = Column(Integer, nullable=False)

    repo = relationship("Repo", back_populates="call_edges")

    __table_args__ = (
        # speeds up "who calls X" / "what does X call" lookups
        Index("ix_call_edges_repo_callee", "repo_id", "callee"),
        Index("ix_call_edges_repo_caller", "repo_id", "caller"),
    )


def _engine_url() -> str:
    if settings.DATABASE_URL:
        return settings.DATABASE_URL
    # local fallback so this is testable without a cloud Postgres account yet
    return "sqlite:///./local_dev.db"


engine = create_engine(_engine_url(),
    pool_pre_ping=True,
    pool_recycle=300,)


def init_db():
    """Creates all tables if they don't exist yet. Safe to call repeatedly."""
    Base.metadata.create_all(bind=engine)
