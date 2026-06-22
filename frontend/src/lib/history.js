// Query history lives entirely in the browser's localStorage — no backend
// table, no auth, no multi-user complexity. Clearing browser data clears
// history. That's intentional (see project decisions).

const HISTORY_KEY = "cie_query_history";
const MAX_HISTORY_ITEMS = 50;

export function getHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    // corrupted localStorage data shouldn't crash the app
    return [];
  }
}

export function addHistoryEntry(entry) {
  // entry: { query, answer, intent, repoUrl, timestamp }
  const history = getHistory();
  const updated = [{ ...entry, id: crypto.randomUUID() }, ...history].slice(
    0,
    MAX_HISTORY_ITEMS
  );

  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(updated));
  } catch {
    // localStorage full or unavailable (e.g. private browsing) — fail silently,
    // history just won't persist this session
  }

  return updated;
}

export function clearHistory() {
  try {
    localStorage.removeItem(HISTORY_KEY);
  } catch {
    // ignore
  }
}
