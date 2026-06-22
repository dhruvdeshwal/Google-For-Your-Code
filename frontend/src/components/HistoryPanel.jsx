import { clearHistory } from "../lib/history";

export default function HistoryPanel({ history, onClear }) {
  function handleClear() {
    clearHistory();
    onClear();
  }

  return (
    <div className="history-panel">
      <div className="history-header">
        <h2>History</h2>
        {history.length > 0 && (
          <button className="link-button" onClick={handleClear}>
            Clear
          </button>
        )}
      </div>

      {history.length === 0 ? (
        <p className="hint">
          Past questions show up here. Stored only in this browser.
        </p>
      ) : (
        <ul className="history-list">
          {history.map((entry) => (
            <li key={entry.id}>
              <p className="history-query">{entry.query}</p>
              <p className="history-meta">
                {new Date(entry.timestamp).toLocaleString()}
              </p>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
