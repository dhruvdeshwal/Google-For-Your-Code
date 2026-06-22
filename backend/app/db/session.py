"""
DB session helper. Simple synchronous SQLAlchemy session — fine for a
single-developer project at this scale (no need for async/connection
pooling complexity yet).
"""
from sqlalchemy.orm import sessionmaker

from app.db.models import engine

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_session():
    return SessionLocal()
