import { useState, useEffect } from "react";
import RepoInput from "./components/RepoInput";
import ChatBox from "./components/ChatBox";
import HistoryPanel from "./components/HistoryPanel";
import { getHistory, addHistoryEntry } from "./lib/history";
import "./App.css";

export default function App() {
  const [activeRepo, setActiveRepo] = useState(null);
  const [history, setHistory] = useState([]);

  useEffect(() => {
    setHistory(getHistory());
  }, []);

  function handleNewAnswer(entry) {
    const updated = addHistoryEntry(entry);
    setHistory(updated);
  }

  function handleHistoryCleared() {
    setHistory([]);
  }

  return (
    <div className="app">
      <header className="app-header">
        <h1>Codebase Intelligence Engine</h1>
        <p className="subtitle">Hybrid search + call-graph Q&A over any GitHub repo</p>
      </header>

      <main className="app-main">
        <div className="primary-column">
          <RepoInput onIndexed={setActiveRepo} activeRepo={activeRepo} />
          <ChatBox activeRepo={activeRepo} onNewAnswer={handleNewAnswer} />
        </div>

        <aside className="sidebar">
          <HistoryPanel history={history} onClear={handleHistoryCleared} />
        </aside>
      </main>
    </div>
  );
}
