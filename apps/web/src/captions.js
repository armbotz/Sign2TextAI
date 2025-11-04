// captions.js

// Initialize captions UI and provide helpers used by app.js.
export function initCaptions(container) {
  if (!container) throw new Error('Captions container element is required');

  const statusEl = document.createElement('div');
  statusEl.className = 'status';
  container.appendChild(statusEl);

  const listEl = document.createElement('div');
  listEl.className = 'list';
  container.appendChild(listEl);

  const entries = []; // rolling buffer of { text, ts }

  function render() {
    const now = Date.now();
    const cutoff = now - 20000; // keep ~20s of rolling lines
    while (entries.length && entries[0].ts < cutoff) entries.shift();

    // Rebuild list (keeps DOM simple/fast)
    listEl.innerHTML = '';
    for (const e of entries) {
      const line = document.createElement('div');
      line.className = 'line';
      line.textContent = e.text;
      listEl.appendChild(line);
    }
    listEl.scrollTop = listEl.scrollHeight;
  }

  function setStatus(text) {
    statusEl.textContent = text;
  }

  function appendLine(text) {
    if (!text || !String(text).trim()) return;
    entries.push({ text: String(text), ts: Date.now() });
    render();
  }

  function clearAll() {
    entries.length = 0;
    render();
  }

  function setTextSize(sizePx) {
    container.style.setProperty('--caption-size', `${sizePx}px`);
  }

  function getText() {
    return entries.map(e => e.text).join('\n');
  }

  return { appendLine, clearAll, setStatus, setTextSize, getText };
}
