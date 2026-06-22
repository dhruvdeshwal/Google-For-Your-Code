import { useState } from "react";
import { queryRepo } from "../lib/api";

const INTENT_LABELS = {
  find_usage: "Where used",
  flow: "Call flow",
  explain: "Explanation",
  general: "General search",
};

export default function ChatBox({ activeRepo, onNewAnswer }) {
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    if (!query.trim() || !activeRepo || loading) return;

    const userQuery = query.trim();
    setQuery("");
    setMessages((prev) => [...prev, { role: "user", text: userQuery }]);
    setLoading(true);

    try {
      const result = await queryRepo(activeRepo.repoId, userQuery);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: result.answer,
          intent: result.intent,
          sources: result.sources || [],
        },
      ]);
      onNewAnswer({
        query: userQuery,
        answer: result.answer,
        intent: result.intent,
        repoUrl: activeRepo.repoUrl,
        timestamp: Date.now(),
      });
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: `Error: ${err.message}`, isError: true },
      ]);
    } finally {
      setLoading(false);
    }
  }

  if (!activeRepo) {
    return (
      <div className="chat-box chat-box-empty">
        <p>Index a repo above to start asking questions.</p>
      </div>
    );
  }

  return (
    <div className="chat-box">
      <div className="messages">
        {messages.length === 0 && (
          <p className="hint">
            Try: "where is X used", "what does X call", or "how does X work"
          </p>
        )}
        {messages.map((m, i) => (
          <div key={i} className={`message message-${m.role}`}>
            {m.role === "assistant" && m.intent && (
              <span className="intent-badge">
                {INTENT_LABELS[m.intent] || m.intent}
              </span>
            )}
            <p className={m.isError ? "error-text" : ""}>{m.text}</p>
            {m.sources && m.sources.length > 0 && (
              <ul className="sources">
                {m.sources.map((s, j) => (
                  <li key={j}>
                    <code>
                      {s.file_path} · {s.name} (lines {s.lines})
                    </code>
                  </li>
                ))}
              </ul>
            )}
          </div>
        ))}
        {loading && <div className="message message-assistant loading">Thinking…</div>}
      </div>

      <form onSubmit={handleSubmit} className="chat-input">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask a question about this repo…"
          disabled={loading}
        />
        <button type="submit" disabled={loading || !query.trim()}>
          Ask
        </button>
      </form>
    </div>
  );
}
