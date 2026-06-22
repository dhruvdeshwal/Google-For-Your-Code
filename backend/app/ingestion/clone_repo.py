"""
Clones a GitHub repo (shallow) into a temp folder and lists files
we care about (.py, .js, .ts, .tsx, .jsx), skipping noise folders
like node_modules, .git, venv, etc.
"""
import os
import shutil
import stat
import subprocess
import uuid
from pathlib import Path

from app.config import settings


def _repo_slug(repo_url: str) -> str:
    """Turn a github URL into a safe folder name, e.g.
    https://github.com/psf/requests -> psf__requests
    """
    cleaned = repo_url.rstrip("/").removesuffix(".git")
    parts = cleaned.split("/")[-2:]
    return "__".join(parts) if len(parts) == 2 else uuid.uuid4().hex[:8]


def _remove_readonly(func, path, excinfo):
    """
    Windows fix:
    If shutil.rmtree() hits a read-only file (common inside .git),
    make it writable and retry.
    """
    os.chmod(path, stat.S_IWRITE)
    func(path)


def clone_repo(repo_url: str) -> str:
    """
    Shallow-clones repo_url into settings.REPOS_DIR/<slug>.
    If that folder already exists, wipes it first (re-clone = fresh index).
    Returns the local path to the cloned repo.
    """
    os.makedirs(settings.REPOS_DIR, exist_ok=True)
    slug = _repo_slug(repo_url)
    dest = os.path.join(settings.REPOS_DIR, slug)

    if os.path.exists(dest):
        shutil.rmtree(dest, onerror=_remove_readonly)

    result = subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, dest],
        capture_output=True,
        text=True,
        timeout=120,
    )

    if result.returncode != 0:
        raise RuntimeError(f"git clone failed: {result.stderr.strip()}")

    return dest


def list_source_files(repo_path: str) -> list[str]:
    """
    Walks repo_path, returns relative paths of files matching
    settings.SUPPORTED_EXTENSIONS, skipping settings.IGNORED_DIRS.
    """
    matched = []
    for root, dirs, files in os.walk(repo_path):
        # prune ignored dirs in-place so os.walk doesn't descend into them
        dirs[:] = [d for d in dirs if d not in settings.IGNORED_DIRS]

        for f in files:
            if Path(f).suffix in settings.SUPPORTED_EXTENSIONS:
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, repo_path)
                matched.append(rel_path)

    return sorted(matched)