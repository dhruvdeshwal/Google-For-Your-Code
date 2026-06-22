import { useState } from "react";
import { indexRepo } from "../lib/api";

export default function RepoInput({ onIndexed, activeRepo }) {
  const [url, setUrl] = useState("");
  const [status, setStatus] = useState("idle"); // idle | indexing | done | error
  const [error, setError] = useState("");
  const [stats, setStats] = useState(null);

  async function handleSubmit(e) {
    e.preventDefault();
    if (!url.trim()) return;

    setStatus("indexing");
    setError("");
    setStats(null);

    try {
      const result = await indexRepo(url.trim());
      setStats(result);
      setStatus("done");
      onIndexed({ repoId: result.repo_id, repoUrl: url.trim() });
    } catch (err) {
      setError(err.message);
      setStatus("error");
    }
  }

  return (
    <div className="repo-input">
      <form onSubmit={handleSubmit}>
        <input
          type="text"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          placeholder="https://github.com/owner/repo"
          disabled={status === "indexing"}
          spellCheck={false}
        />
        <button type="submit" disabled={status === "indexing" || !url.trim()}>
          {status === "indexing" ? "Indexing…" : "Index repo"}
        </button>
      </form>

      {status === "indexing" && (
        <p className="status status-indexing">
          Cloning, parsing, and embedding — this can take a minute on larger repos.
        </p>
      )}

      {status === "error" && (
        <p className="status status-error">Failed to index: {error}</p>
      )}

      {status === "done" && stats && (
        <p className="status status-done">
          Indexed {stats.file_count} files · {stats.chunk_count} chunks ·{" "}
          {stats.call_edge_count} call edges
        </p>
      )}

      {activeRepo && status !== "indexing" && (
        <p className="active-repo">
          Active: <code>{activeRepo.repoUrl}</code>
        </p>
      )}
    </div>
  );
}
