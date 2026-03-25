// init captions
export function initCaptions(container) {
  if (!container) throw new Error('Captions container element is required');

  const statusEl = document.createElement('div');
  statusEl.className = 'status';
  container.appendChild(statusEl);

  const listEl = document.createElement('div');
  listEl.className = 'list';
  container.appendChild(listEl);

  // Keep ALL lines for saving/history
  const entries = [];

  // Only SHOW a rolling window (ms)
  const WINDOW_MS = 120000;

  // Safety cap so memory can't grow forever
  const MAX_ENTRIES = 4000;

  function render() {
    const now = Date.now();
    const cutoff = now - WINDOW_MS;

    // Show only recent lines, but DO NOT delete old ones from `entries`
    listEl.innerHTML = '';

    for (let i = Math.max(0, entries.length - 5000); i < entries.length; i++) {
      const entry = entries[i];
      if (entry.ts < cutoff) continue;

      const line = document.createElement('div');
      line.className = 'line';
      line.textContent = entry.text;
      listEl.appendChild(line);
    }

    listEl.scrollTop = listEl.scrollHeight;
  }

  function setStatus(text) {
    statusEl.textContent = text;
  }

  function appendLine(text) {
    const clean = String(text ?? '').trim();
    if (!clean) return;

    entries.push({ text: clean, ts: Date.now() });

    // Cap memory (drop oldest if too big)
    if (entries.length > MAX_ENTRIES) {
      entries.splice(0, entries.length - MAX_ENTRIES);
    }

    render();
  }

  function clearAll() {
    entries.length = 0;
    render();
  }

  function setTextSize(size) {
    container.style.setProperty('--caption-size', `${size}px`);
  }

  // Full session text (NOT just the last 20 seconds)
  function getText() {
    return entries.map((e) => e.text).join('\n');
  }

  return { appendLine, clearAll, setStatus, setTextSize, getText };
}
