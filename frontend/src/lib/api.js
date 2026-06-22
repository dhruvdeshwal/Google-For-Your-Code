// Central place for all backend calls.
// In dev this points at your local FastAPI server. Before deploying to
// Vercel, set VITE_API_URL to your Render backend URL as an env var.
const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

async function post(path, body) {
  const res = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`${res.status} ${res.statusText}: ${text}`);
  }

  return res.json();
}

export function indexRepo(repoUrl) {
  return post("/index", { repo_url: repoUrl });
}

export function queryRepo(repoId, query) {
  return post("/query", { repo_id: repoId, query });
}

export function checkHealth() {
  return fetch(`${API_URL}/health`).then((res) => res.json());
}
