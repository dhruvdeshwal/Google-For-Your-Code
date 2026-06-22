"""
Central config — loads all secrets/URLs from environment variables.
Never hardcode keys here. Use a local .env file (see .env.example).
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # LLM
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

    # Embeddings / reranker
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")

    JINA_API_KEY: str = os.getenv("JINA_API_KEY", "")

    # Vector DB
    QDRANT_URL: str = os.getenv("QDRANT_URL", "")
    QDRANT_API_KEY: str = os.getenv("QDRANT_API_KEY", "")

    # Relational DB (call graph, repo metadata, query history)
    DATABASE_URL: str = os.getenv("DATABASE_URL", "")

    # App
    ENV: str = os.getenv("ENV", "development")

    # Where cloned repos are temporarily stored on disk
    REPOS_DIR: str = os.getenv("REPOS_DIR", "repos_tmp")

    # File extensions we parse/index. Keep this small on purpose.
    SUPPORTED_EXTENSIONS: tuple = (".py", ".js", ".ts", ".tsx", ".jsx")

    # Folders we never want to walk into
    IGNORED_DIRS: tuple = (
        ".git", "node_modules", "venv", ".venv", "__pycache__",
        "dist", "build", ".next", "env",
    )


settings = Settings()
