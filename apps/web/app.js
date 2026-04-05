import { stopStream } from './camera.js';
import { initCaptions } from './captions.js';
import { createGoogleSttSource } from './googleSttSource.js';

document.addEventListener('DOMContentLoaded', () => {
  const videoEl = document.getElementById('video');
  const captionsEl = document.getElementById('captions');

  const startBtn = document.getElementById('start');
  const pauseBtn = document.getElementById('pause');
  const resumeBtn = document.getElementById('resume');
  const stopBtn = document.getElementById('stop');
  const clearBtn = document.getElementById('clear');
  const saveBtn = document.getElementById('save');

  const modeAslBtn = document.getElementById('mode-asl');
  const modeSpeechBtn = document.getElementById('mode-speech');

  const sizeSlider = document.getElementById('captionSize');
  const sizeLabel = document.getElementById('captionSizeLabel');
  const aslWindowMsInput = document.getElementById('aslWindowMs');
  const aslWindowMsLabel = document.getElementById('aslWindowMsLabel');
  const aslStepMsInput = document.getElementById('aslStepMs');
  const aslStepMsLabel = document.getElementById('aslStepMsLabel');
  const aslMinConfInput = document.getElementById('aslMinConfidence');
  const aslMinConfLabel = document.getElementById('aslMinConfidenceLabel');

  const modal = document.getElementById('consent-modal');
  const acceptBtn = document.getElementById('consent-accept');
  const declineBtn = document.getElementById('consent-decline');

  const uiStatusText = document.getElementById('ui-status-text');
  const aslDebugBadge = document.getElementById('asl-debug-badge');

  const historyListEl = document.getElementById('history-list');
  const historyEmptyEl = document.getElementById('history-empty');
  const historyMenuButton = document.getElementById('history-menu-button');
  const historyMenu = document.getElementById('history-menu');
  const historyClearAllBtn = document.getElementById('history-clear-all');
  const historyItemTemplate = document.getElementById('history-item-template');

  const authRequiredBanner = document.getElementById('auth-required-banner');

  // ---- helpers ----
  const pickEl = (...ids) => {
    for (const id of ids) {
      const el = document.getElementById(id);
      if (el) return el;
    }
    return null;
  };

  // Prevent “pointerup + click” from toggling twice (used for TTS only)
  function wireTap(el, fn) {
    if (!el) return;
    let last = 0;
    const handler = (e) => {
      const now = Date.now();
      if (now - last < 350) {
        e.preventDefault?.();
        e.stopPropagation?.();
        return;
      }
      last = now;
      fn(e);
    };
    el.addEventListener('pointerup', handler);
    el.addEventListener('click', handler);
  }

  // ---- Language selection ----
  const langFromSel = pickEl('lang-from', 'language-from', 'langFrom', 'fromLang');
  const langToSel = pickEl('lang-to', 'language-to', 'langTo', 'toLang');

  // ---- Speaker toggle button ----
  const ttsToggleBtn = pickEl('tts-toggle', 'speaker-toggle', 'ttsToggle', 'speakerToggle');

  const VOICE_LANGS = [
    { key: 'en', label: 'English', stt: 'en-US' },
    { key: 'es', label: 'Spanish', stt: 'es-ES' },
    { key: 'ar', label: 'Arabic', stt: 'ar-SA' },
    { key: 'hy', label: 'Armenian', stt: 'hy-AM' },
  ];
  const VOICE_LANG_KEYS = new Set(VOICE_LANGS.map(l => l.key));

  const captions = initCaptions(captionsEl);

  const appState = {
    mode: 'speech',
    running: false,
    paused: false,
    micStream: null,
    camStream: null,
    abort: null,
    busy: false,
    speechSource: null,
    sessionStartedAt: null,
    voiceFromLang: 'en',
    voiceToLang: 'en',
<<<<<<< HEAD
    peerConnection: null,
    sseSource: null,
=======
    aslTimer: null,
    aslBusy: false,
    aslLastPrediction: '',
    aslLastAt: 0,
    aslFrameSampler: null,
    aslFrameBuffer: [],
    aslPendingStep: false,
    aslStats: {
      sent: 0,
      completed: 0,
      droppedBusy: 0,
      avgLatencyMs: 0,
      lastFramesPerWindow: 0,
      apiErrors: 0,
    },
    aslSkippedTicks: 0,
    aslBackoffUntil: 0,
    aslLastError: '',
>>>>>>> d2af9830796d042d2c8b9fc07a237d55d9bc6d6f
  };

  let dirty = false;

  // -----------------------------
  // Auth state (UI is handled by index.html)
  // -----------------------------
  const authState = {
    checked: true,
    user: window.__AUTH_USER__ || null, // index.html sets this
    lastToastAt: 0,
  };

  function isAuthed() {
    return !!authState.user;
  }

  function isAuthRequired() {
    return window.APP_CONFIG?.AUTH_REQUIRED !== false;
  }

  function syncAuthFromWindow() {
    authState.user = window.__AUTH_USER__ || null;
  }

  window.addEventListener('auth:changed', (ev) => {
    authState.user = ev?.detail?.user || null;
    onAuthScopeMaybeChanged();
    updateModeUI();
    setStatusForState();
  });

  function setAuthRequiredBanner(show) {
    if (window.AUTH?.showRequiredBanner && window.AUTH?.hideRequiredBanner) {
      show ? window.AUTH.showRequiredBanner() : window.AUTH.hideRequiredBanner();
      return;
    }
    if (!authRequiredBanner) return;
    authRequiredBanner.classList.toggle('hidden', !show);
  }

  function showAuthToast(msg, ms = 2500) {
    const now = Date.now();
    if (now - authState.lastToastAt < 400) return;
    authState.lastToastAt = now;

    if (uiStatusText && msg) {
      uiStatusText.textContent = msg;
      setTimeout(() => {
        if (uiStatusText.textContent === msg) setStatusForState();
      }, ms);
    } else {
      captions.setStatus(msg);
      setTimeout(() => setStatusForState(), ms);
    }
  }

  function authLoginRedirect() {
    if (!isAuthRequired()) return;
    const backend =
      window.AUTH?.backend ||
      window.APP_CONFIG?.BACKEND ||
      document.querySelector('meta[name="backend-base"]')?.content ||
      'http://127.0.0.1:8000';

    const next = encodeURIComponent(window.location.origin);
    window.location.href = `${String(backend).replace(/\/$/, '')}/auth/login?next=${next}`;
  }

  async function ensureAuthForVoiceOrPrompt() {
    if (!isAuthRequired()) return true;
    syncAuthFromWindow();

    if (appState.mode !== 'speech') return true;
    if (isAuthed()) return true;

    // try a refresh via index.html helper (if available)
    try {
      if (window.AUTH?.refresh) await window.AUTH.refresh();
    } catch { }

    syncAuthFromWindow();
    if (isAuthed()) return true;

    setAuthRequiredBanner(true);
    showAuthToast('Please sign in with Google to start Voice.');
    return false;
  }

  // -----------------------------
  // Per-user localStorage keys
  // -----------------------------
  const KEY_BASE = {
    HISTORY: 'aslHistorySessions',
    TTS: 'ttsEnabled',
    LANG_FROM: 'voiceFromLang',
    LANG_TO: 'voiceToLang',
    CAPTION_SIZE: 'captionSize',
    ASL_WINDOW_MS: 'aslWindowMs',
    ASL_STEP_MS: 'aslStepMs',
    ASL_MIN_CONF: 'aslMinConfidence',
  };

  function userScope() {
    const sub = authState.user?.sub || window.__AUTH_USER__?.sub;
    return sub ? String(sub) : 'anon';
  }

  function scopedKey(base) {
    return `${base}:${userScope()}`;
  }

  function migrateIfMissing(oldKey, newKey) {
    try {
      const hasNew = localStorage.getItem(newKey);
      if (hasNew != null) return;
      const old = localStorage.getItem(oldKey);
      if (old == null) return;
      localStorage.setItem(newKey, old);
    } catch { }
  }

  function onAuthScopeMaybeChanged() {
    const scope = userScope();
    if (scope !== 'anon') {
      migrateIfMissing(KEY_BASE.HISTORY, scopedKey(KEY_BASE.HISTORY));
      migrateIfMissing(KEY_BASE.TTS, scopedKey(KEY_BASE.TTS));
      migrateIfMissing(KEY_BASE.LANG_FROM, scopedKey(KEY_BASE.LANG_FROM));
      migrateIfMissing(KEY_BASE.LANG_TO, scopedKey(KEY_BASE.LANG_TO));
      migrateIfMissing(KEY_BASE.CAPTION_SIZE, scopedKey(KEY_BASE.CAPTION_SIZE));
      migrateIfMissing(KEY_BASE.ASL_WINDOW_MS, scopedKey(KEY_BASE.ASL_WINDOW_MS));
      migrateIfMissing(KEY_BASE.ASL_STEP_MS, scopedKey(KEY_BASE.ASL_STEP_MS));
      migrateIfMissing(KEY_BASE.ASL_MIN_CONF, scopedKey(KEY_BASE.ASL_MIN_CONF));
    }

    loadSavedVoiceLangs();
    applyCaptionSizeFromStorage();
    loadAslTuningFromStorage();
    setTtsEnabled(loadTtsEnabled(), false);
    updateTtsButtonUI();

    renderHistory(loadHistory());
  }

  function langLabel(key) {
    if (key === 'asl') return 'ASL';
    const found = VOICE_LANGS.find(l => l.key === key);
    return found ? found.label : String(key || '');
  }

  function sttCodeForVoiceLang(key) {
    const found = VOICE_LANGS.find(l => l.key === key);
    return found?.stt || 'en-US';
  }

  // -----------------------------
  // Backend endpoints
  // -----------------------------
  let BACKEND_HTTP_BASE = window.APP_CONFIG?.BACKEND || 'http://127.0.0.1:8000';
  let BACKEND_WS_URL = '';
  let TRANSLATE_URL = '';
  let TTS_URL = '';
  let HEALTH_URL = '';

  function updateBackendUrls(base) {
    BACKEND_HTTP_BASE = base.replace(/\/+$/, '');
    try {
      const u = new URL(BACKEND_HTTP_BASE);
      const wsOrigin = u.origin.replace(/^https:/, 'wss:').replace(/^http:/, 'ws:');
      BACKEND_WS_URL = `${wsOrigin}/ws/stt`;
    } catch {
      const b = BACKEND_HTTP_BASE.replace(/^https:/, 'wss:').replace(/^http:/, 'ws:');
      BACKEND_WS_URL = `${b.replace(/\/+$/, '')}/ws/stt`;
    }
    TRANSLATE_URL = `${BACKEND_HTTP_BASE}/api/translate`;
    TTS_URL = `${BACKEND_HTTP_BASE}/api/tts`;
    HEALTH_URL = `${BACKEND_HTTP_BASE}/`;

    // Also update global config if needed by other modules
    if (window.APP_CONFIG) window.APP_CONFIG.BACKEND = BACKEND_HTTP_BASE;
  }

  updateBackendUrls(BACKEND_HTTP_BASE);

  async function ensureBackendReachable() {
    // 1. Try currently configured URL
    let health = await backendHealthCheck(2000);
    if (health.ok) return true;

    // 2. If it's not the default local, try local
    const localHost = 'http://127.0.0.1:8000';
    if (BACKEND_HTTP_BASE !== localHost) {
      console.log("Trying local fallback...");
      const oldBase = BACKEND_HTTP_BASE;
      updateBackendUrls(localHost);
      health = await backendHealthCheck(1500);
      if (health.ok) {
        localStorage.removeItem('demo_api_url');
        return true;
      }
      updateBackendUrls(oldBase); // Restore
    }

    // 3. Prompt for ngrok
    const promptMsg = "Could not connect to API at " + BACKEND_HTTP_BASE + "\n\nPlease enter the ngrok URL (e.g. https://xyz.ngrok-free.app):";
    const newUrl = prompt(promptMsg, BACKEND_HTTP_BASE.includes('ngrok') ? BACKEND_HTTP_BASE : '');

    if (newUrl && newUrl.trim()) {
      const cleanUrl = newUrl.trim().replace(/\/$/, '');
      updateBackendUrls(cleanUrl);
      health = await backendHealthCheck(2500);
      if (health.ok) {
        localStorage.setItem('demo_api_url', cleanUrl);
        alert("Connected to " + cleanUrl);
        return true;
      } else {
        alert("Failed to connect to " + cleanUrl + ". Please try again.");
        return ensureBackendReachable(); // Recursive retry
      }
    }

    return false;
  }

  const resetApiBtn = document.getElementById('reset-api-button');
  if (resetApiBtn) {
    resetApiBtn.addEventListener('click', () => {
      const current = localStorage.getItem('demo_api_url') || 'http://127.0.0.1:8000';
      const n = prompt("Reset API URL:", current);
      if (n !== null) {
        const clean = n.trim() || 'http://127.0.0.1:8000';
        localStorage.setItem('demo_api_url', clean);
        updateBackendUrls(clean);
        location.reload();
      }
    });
  }

  // ---- HISTORY ----
  let selectedHistoryId = null;
  let lastHistoryFingerprint = '';

  function loadHistory() {
    try { return JSON.parse(localStorage.getItem(scopedKey(KEY_BASE.HISTORY)) || '[]'); }
    catch { return []; }
  }

  function saveHistory(list) {
    try { localStorage.setItem(scopedKey(KEY_BASE.HISTORY), JSON.stringify(list)); }
    catch { }
  }

  function formatTimestamp(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '';
    const now = new Date();

    const isToday = d.toDateString() === now.toDateString();
    const yest = new Date();
    yest.setDate(now.getDate() - 1);
    const isYesterday = d.toDateString() === yest.toDateString();

    const time = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    if (isToday) return `Today, ${time}`;
    if (isYesterday) return `Yesterday, ${time}`;
    return `${d.toLocaleDateString()} ${time}`;
  }

  function closeAllHistoryItemMenus(except = null) {
    document.querySelectorAll('.history-item-menu').forEach(menu => {
      if (menu !== except) menu.classList.add('hidden');
    });
  }

  function closeAllMenus(except = null) {
    if (historyMenu && historyMenu !== except) historyMenu.classList.add('hidden');
    closeAllHistoryItemMenus(except);
  }

  function viewHistoryEntry(item) {
    if (!item || !item.text) return;

    captions.clearAll();
    const lines = item.text.split(/\r?\n/);
    for (const line of lines) if (line.trim()) captions.appendLine(line);

    dirty = false;
    appState.running = false;
    appState.paused = false;
    setStatusForState();

    selectedHistoryId = item.id;
    renderHistory(loadHistory());
  }

  function renderHistory(list) {
    if (!historyListEl || !historyEmptyEl || !historyItemTemplate) return;

    const sessions = list || loadHistory();
    historyListEl.innerHTML = '';

    if (!sessions.length) {
      historyEmptyEl.style.display = 'block';
      return;
    }
    historyEmptyEl.style.display = 'none';

    const tplRoot = historyItemTemplate.content.firstElementChild;
    if (!tplRoot) return;

    sessions.forEach((item) => {
      const root = tplRoot.cloneNode(true);
      root.dataset.id = String(item.id);

      root.classList.remove('bg-white/5', 'bg-white/10', 'ring-1', 'ring-white/20');
      if (item.id === selectedHistoryId) root.classList.add('bg-white/10', 'ring-1', 'ring-white/20');
      else root.classList.add('bg-white/5');

      const snippetEl = root.querySelector('.history-snippet');
      const metaEl = root.querySelector('.history-meta');
      const menuBtn = root.querySelector('.history-item-menu-button');
      const menuEl = root.querySelector('.history-item-menu');
      const deleteBtn = root.querySelector('.history-item-delete');

      const firstLine = (item.text || '').split(/\r?\n/).find((l) => l.trim()) || '(empty session)';
      const preview = firstLine.length > 80 ? firstLine.slice(0, 77) + '...' : firstLine;

      if (snippetEl) snippetEl.textContent = preview;
      if (metaEl) {
        const modeLabel = item.mode === 'asl' ? 'ASL' : 'Voice';
        metaEl.textContent = `${modeLabel} • ${formatTimestamp(item.startedAt)}`;
      }

      root.addEventListener('click', (e) => {
        const target = e.target;
        if (target instanceof Element &&
          (target.closest('.history-item-menu-button') || target.closest('.history-item-menu'))) return;

        selectedHistoryId = item.id;
        viewHistoryEntry(item);
        closeAllMenus();
      });

      if (menuBtn && menuEl) {
        menuBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          const isOpen = !menuEl.classList.contains('hidden');
          closeAllMenus();
          if (!isOpen) menuEl.classList.remove('hidden');
        });
      }

      if (deleteBtn && menuEl) {
        deleteBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          const current = loadHistory();
          const filtered = current.filter(sess => sess.id !== item.id);
          saveHistory(filtered);

          if (selectedHistoryId === item.id) {
            selectedHistoryId = null;
            captions.clearAll();
          }

          renderHistory(filtered);
          closeAllMenus();
        });
      }

      historyListEl.appendChild(root);
    });

    closeAllHistoryItemMenus();
  }

  function addHistoryEntry(text) {
    const clean = (text || '').trim();
    if (!clean) return;

    const fp = `${appState.mode}|${appState.sessionStartedAt || ''}|${clean.length}|${clean.slice(0, 64)}`;
    if (fp === lastHistoryFingerprint) return;
    lastHistoryFingerprint = fp;

    const list = loadHistory();
    const entry = {
      id: `${Date.now()}_${Math.random().toString(16).slice(2)}`,
      mode: appState.mode,
      startedAt: appState.sessionStartedAt || new Date().toISOString(),
      text: clean,
    };
    list.unshift(entry);

    const MAX_SESSIONS = 20;
    if (list.length > MAX_SESSIONS) list.length = MAX_SESSIONS;

    saveHistory(list);
    renderHistory(list);
  }

  function playFeedback() {
    try {
      navigator.vibrate?.(150);
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      const ctx = new Ctx();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'square';
      osc.frequency.setValueAtTime(600, ctx.currentTime);
      gain.gain.setValueAtTime(0.05, ctx.currentTime);
      osc.connect(gain).connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.15);
      setTimeout(() => { try { ctx.close?.(); } catch { } }, 300);
    } catch { }
  }

  // ---------------------------
  // Language + translation logic
  // ---------------------------
  function loadSavedVoiceLangs() {
    const savedFrom = (localStorage.getItem(scopedKey(KEY_BASE.LANG_FROM)) || '').trim();
    const savedTo = (localStorage.getItem(scopedKey(KEY_BASE.LANG_TO)) || '').trim();

    appState.voiceFromLang = VOICE_LANG_KEYS.has(savedFrom) ? savedFrom : 'en';
    appState.voiceToLang = VOICE_LANG_KEYS.has(savedTo) ? savedTo : 'en';
  }

  function persistVoiceLangs() {
    try {
      localStorage.setItem(scopedKey(KEY_BASE.LANG_FROM), appState.voiceFromLang);
      localStorage.setItem(scopedKey(KEY_BASE.LANG_TO), appState.voiceToLang);
    } catch { }
  }

  function getEffectiveLangs() {
    if (appState.mode === 'asl') return { from: 'asl', to: 'en' };
    return { from: appState.voiceFromLang, to: appState.voiceToLang };
  }

  function updateLanguageUI() {
    if (!langFromSel || !langToSel) return;

    const { from, to } = getEffectiveLangs();
    const lockNow = appState.running || appState.busy;

    if (appState.mode === 'asl') {
      langFromSel.disabled = true;
      langToSel.disabled = true;
      langFromSel.value = 'asl';
      langToSel.value = 'en';
    } else {
      langFromSel.disabled = !!lockNow;
      langToSel.disabled = !!lockNow;
      langFromSel.value = from;
      langToSel.value = to;
    }
  }

  const _translateCache = new Map();
  const MAX_TRANSLATE_CACHE = 300;
  let _translateSeq = 0;

  function shouldTranslate() {
    if (appState.mode !== 'speech') return false;
    const { from, to } = getEffectiveLangs();
    return !!from && !!to && from !== to;
  }

  function cacheSetBounded(key, val) {
    _translateCache.set(key, val);
    if (_translateCache.size > MAX_TRANSLATE_CACHE) {
      const firstKey = _translateCache.keys().next().value;
      if (firstKey !== undefined) _translateCache.delete(firstKey);
    }
  }

  async function translateViaBackend(text, fromKey, toKey) {
    const clean = (text || '').trim();
    if (!clean) return '';

    const cacheKey = `${fromKey}|${toKey}|${clean}`;
    if (_translateCache.has(cacheKey)) return _translateCache.get(cacheKey);

    if (!appState.abort) appState.abort = new AbortController();

    const res = await fetch(TRANSLATE_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: appState.abort.signal,
      credentials: 'include',
      body: JSON.stringify({
        text: clean,
        from_lang: fromKey,
        to_lang: toKey,
        include_source: false,
      }),
    });

    if (!res.ok) throw new Error(`translate ${res.status}`);

    const data = await res.json();
    const out = (data?.translatedText || '').trim() || clean;

    cacheSetBounded(cacheKey, out);
    return out;
  }

  async function backendHealthCheck(timeoutMs = 1800) {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const res = await fetch(HEALTH_URL, {
        method: 'GET',
        signal: ctrl.signal,
        cache: 'no-store',
        credentials: 'omit',
        headers: { 'ngrok-skip-browser-warning': 'true' }, // Bypass ngrok landing page
      });
      if (!res.ok) return { ok: false, status: res.status };
      const data = await res.json().catch(() => ({}));
      return { ok: true, data };
    } catch (e) {
      return { ok: false, error: e };
    } finally {
      clearTimeout(t);
    }
  }

  // ---- Caption size (scoped) ----
  function applyCaptionSizeFromStorage() {
    const savedSize = parseInt(localStorage.getItem(scopedKey(KEY_BASE.CAPTION_SIZE)) || '16', 10);
    if (sizeSlider) sizeSlider.value = savedSize;
    if (sizeLabel) sizeLabel.textContent = `${savedSize}pt`;
    captions.setTextSize(savedSize);
  }

  function getAslWindowMs() {
    const raw = parseInt((aslWindowMsInput?.value || '').trim(), 10);
    return Number.isFinite(raw) ? Math.min(3000, Math.max(500, raw)) : 1000;
  }

  function getAslStepMs() {
    const raw = parseInt((aslStepMsInput?.value || '').trim(), 10);
    return Number.isFinite(raw) ? Math.min(2000, Math.max(200, raw)) : 500;
  }

  function getAslMinConfidence() {
    const raw = parseFloat((aslMinConfInput?.value || '').trim());
    return Number.isFinite(raw) ? Math.min(0.99, Math.max(0.0, raw)) : 0.4;
  }

  function updateAslTuningLabels() {
    if (aslWindowMsLabel) aslWindowMsLabel.textContent = `${getAslWindowMs()} ms`;
    if (aslStepMsLabel) aslStepMsLabel.textContent = `${getAslStepMs()} ms`;
    if (aslMinConfLabel) aslMinConfLabel.textContent = getAslMinConfidence().toFixed(2);
  }

  function loadAslTuningFromStorage() {
    try {
      if (aslWindowMsInput) {
        const saved = parseInt(localStorage.getItem(scopedKey(KEY_BASE.ASL_WINDOW_MS)) || '1000', 10);
        aslWindowMsInput.value = String(Number.isFinite(saved) ? Math.min(3000, Math.max(500, saved)) : 1000);
      }
      if (aslStepMsInput) {
        const saved = parseInt(localStorage.getItem(scopedKey(KEY_BASE.ASL_STEP_MS)) || '500', 10);
        aslStepMsInput.value = String(Number.isFinite(saved) ? Math.min(2000, Math.max(200, saved)) : 500);
      }
      if (aslMinConfInput) {
        const saved = parseFloat(localStorage.getItem(scopedKey(KEY_BASE.ASL_MIN_CONF)) || '0.40');
        aslMinConfInput.value = String(Number.isFinite(saved) ? Math.min(0.99, Math.max(0.0, saved)) : 0.4);
      }
    } catch { }
    updateAslTuningLabels();
  }

  function persistAslTuning() {
    try {
      localStorage.setItem(scopedKey(KEY_BASE.ASL_WINDOW_MS), String(getAslWindowMs()));
      localStorage.setItem(scopedKey(KEY_BASE.ASL_STEP_MS), String(getAslStepMs()));
      localStorage.setItem(scopedKey(KEY_BASE.ASL_MIN_CONF), String(getAslMinConfidence()));
    } catch { }
  }

  // ---- TTS ----
  const tts = {
    enabled: true,
    queue: [],
    playing: false,
    token: 0,
    audio: new Audio(),
    currentUrl: null,
    currentResolve: null,
    fetchAbort: null,
    lastQueued: '',
    lastSpoken: '',
  };

  function loadTtsEnabled() {
    const raw = (localStorage.getItem(scopedKey(KEY_BASE.TTS)) || '').trim().toLowerCase();
    if (raw === 'false' || raw === '0' || raw === 'off') return false;
    if (raw === 'true' || raw === '1' || raw === 'on') return true;
    return true;
  }

  function updateTtsButtonUI() {
    if (!ttsToggleBtn) return;
    ttsToggleBtn.classList.toggle('tts-off', !tts.enabled);
    ttsToggleBtn.setAttribute('aria-pressed', String(tts.enabled));
    ttsToggleBtn.setAttribute('title', tts.enabled ? 'Sound on' : 'Silent');

    const icon = ttsToggleBtn.querySelector('.material-symbols-outlined');
    if (icon) icon.textContent = tts.enabled ? 'volume_up' : 'volume_off';
  }

  function stopTtsNow() {
    tts.token++;
    tts.queue.length = 0;

    try { tts.fetchAbort?.abort(); } catch { }
    tts.fetchAbort = null;

    try {
      tts.audio.pause();
      tts.audio.currentTime = 0;
    } catch { }

    try { tts.audio.src = ''; } catch { }

    if (tts.currentUrl) {
      try { URL.revokeObjectURL(tts.currentUrl); } catch { }
      tts.currentUrl = null;
    }

    if (tts.currentResolve) {
      try { tts.currentResolve(); } catch { }
      tts.currentResolve = null;
    }

    tts.playing = false;
  }

  function setTtsEnabled(next, persist = true) {
    tts.enabled = !!next;
    if (persist) {
      try { localStorage.setItem(scopedKey(KEY_BASE.TTS), tts.enabled ? 'true' : 'false'); } catch { }
    }
    updateTtsButtonUI();
    if (!tts.enabled) stopTtsNow();
  }

  async function _playNextTtsIfAny() {
    if (!tts.enabled) return;
    if (tts.playing) return;
    if (!tts.queue.length) return;
    if (!appState.running || appState.paused) return;

    const item = tts.queue.shift();
    if (!item || !item.text) return;

    const myToken = ++tts.token;
    tts.playing = true;
    tts.lastSpoken = (item.text || '').trim();

    const ctrl = new AbortController();
    tts.fetchAbort = ctrl;

    try {
      const res = await fetch(TTS_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: ctrl.signal,
        credentials: 'include',
        body: JSON.stringify({ text: item.text, lang: item.lang }),
      });

      if (!res.ok) throw new Error(`tts ${res.status}`);

      const audioBytes = await res.arrayBuffer();
      if (myToken !== tts.token || !tts.enabled) return;

      try { tts.audio.pause(); } catch { }
      try { tts.audio.currentTime = 0; } catch { }

      if (tts.currentUrl) {
        try { URL.revokeObjectURL(tts.currentUrl); } catch { }
        tts.currentUrl = null;
      }

      const blob = new Blob([audioBytes], { type: 'audio/mpeg' });
      const url = URL.createObjectURL(blob);
      tts.currentUrl = url;

      tts.audio.src = url;
      tts.audio.preload = 'auto';

      await new Promise((resolve) => {
        tts.currentResolve = resolve;

        const done = () => {
          tts.audio.removeEventListener('ended', done);
          tts.audio.removeEventListener('error', done);
          if (tts.currentResolve === resolve) tts.currentResolve = null;
          resolve();
        };

        tts.audio.addEventListener('ended', done, { once: true });
        tts.audio.addEventListener('error', done, { once: true });

        tts.audio.play().catch(() => done());
      });

      if (tts.currentUrl) {
        try { URL.revokeObjectURL(tts.currentUrl); } catch { }
        tts.currentUrl = null;
      }
    } catch {
      // ignore
    } finally {
      if (myToken === tts.token) {
        tts.fetchAbort = null;
        tts.playing = false;
      }
      if (tts.enabled && appState.running && !appState.paused) {
        _playNextTtsIfAny().catch(() => { });
      }
    }
  }

  function enqueueTts(text, lang) {
    if (!tts.enabled) return;
    if (!appState.running || appState.paused) return;

    const clean = (text || '').trim();
    if (!clean) return;

    const MAX_QUEUE = 3;
    if (clean === tts.lastQueued) return;
    tts.lastQueued = clean;

    if (tts.queue.length >= MAX_QUEUE) {
      tts.queue.splice(0, tts.queue.length - (MAX_QUEUE - 1));
    }

    tts.queue.push({ text: clean, lang: lang || 'en' });
    _playNextTtsIfAny().catch(() => { });
  }

  async function handleFinalTranscript(text) {
    const clean = (text || '').trim();
    if (!clean) return;

    if (!shouldTranslate()) {
      captions.appendLine(clean);
      dirty = true;
      return;
    }

    const { from, to } = getEffectiveLangs();
    const seq = ++_translateSeq;

    try {
      const translated = await translateViaBackend(clean, from, to);
      if (seq !== _translateSeq) return;
      if (!appState.running) return;

      captions.appendLine(translated);
      dirty = true;

      enqueueTts(translated, to);
    } catch {
      if (seq !== _translateSeq) return;
      if (!appState.running) return;
      captions.appendLine(clean);
      dirty = true;
    }
  }

  function updateControls() {
    const lock = appState.busy;

    if (startBtn) startBtn.disabled = lock || appState.running;
    if (pauseBtn) pauseBtn.disabled = lock || !appState.running || appState.paused;
    if (resumeBtn) resumeBtn.disabled = lock || !appState.running || !appState.paused;
    if (stopBtn) stopBtn.disabled = lock || !appState.running;

    // Clear button should be enabled if there is ANY text in the transcript
    const hasText = captions && captions.getText && captions.getText().trim().length > 0;
    if (clearBtn) clearBtn.disabled = lock || (!appState.running && !dirty && !hasText);

    updateLanguageUI();
  }

  function updateModeUI() {
    const isSpeech = appState.mode === 'speech';
    if (modeAslBtn) modeAslBtn.classList.toggle('active', !isSpeech);
    if (modeSpeechBtn) modeSpeechBtn.classList.toggle('active', isSpeech);
    if (modeAslBtn) modeAslBtn.setAttribute('aria-pressed', String(!isSpeech));
    if (modeSpeechBtn) modeSpeechBtn.setAttribute('aria-pressed', String(isSpeech));

    setAuthRequiredBanner(isAuthRequired() && isSpeech && !isAuthed());
    updateLanguageUI();
  }

  function stopAllMedia() {
    try { appState.micStream?.getTracks().forEach(t => t.stop()); } catch { }
    try { appState.camStream && stopStream(appState.camStream, videoEl); } catch { }
    appState.micStream = null;
    appState.camStream = null;
  }

  function abortInFlight() {
    try { appState.abort?.abort(); } catch { }
    appState.abort = null;
    _translateSeq++;
  }

  function setStatusForState() {
    const { from, to } = getEffectiveLangs();

    let captionStatus;
    if (!appState.running) captionStatus = '● Ready';
    else if (appState.paused) captionStatus = '■ Paused';
    else {
      if (appState.mode === 'speech') captionStatus = `▲ Listening (Voice: ${langLabel(from)})`;
      else captionStatus = '▲ Capturing (ASL)';
    }
    captions.setStatus(captionStatus);

    if (uiStatusText) {
      let uiText;
      if (!appState.running) {
        uiText = appState.busy ? 'Connecting… (Backend handshake)' : 'Ready • Press Start to begin';
      } else if (appState.paused) {
        uiText = 'Paused • Press Resume to continue';
      } else {
        if (appState.mode === 'speech') {
          uiText = shouldTranslate()
            ? `Translating… (Voice: ${langLabel(from)} → ${langLabel(to)})`
            : `Listening… (Voice: ${langLabel(from)})`;
        } else {
          // If there are glosses, show them plus translating state
          if (appState.currentGlosses && appState.currentGlosses !== "NOTHING") {
            uiText = `Signs: ${appState.currentGlosses} ➔ Translating…`;
          } else {
            uiText = 'Translating… (ASL → English)';
          }
        }
      }
      uiStatusText.textContent = uiText;
    }

    if (aslDebugBadge) {
      const isAslActive = appState.mode === 'asl' && appState.running;
      aslDebugBadge.classList.toggle('hidden', !isAslActive);
      if (isAslActive) {
        const s = appState.aslStats || {};
        const sent = Number(s.sent || 0);
        const completed = Number(s.completed || 0);
        const dropped = Number(s.droppedBusy || 0);
        const errors = Number(s.apiErrors || 0);
        const avg = Math.round(Number(s.avgLatencyMs || 0));
        const frames = Number(s.lastFramesPerWindow || 0);
        const inflight = appState.aslBusy ? 'yes' : 'no';
        aslDebugBadge.textContent =
          `ASL debug • sent:${sent} done:${completed} dropped:${dropped} err:${errors} avg:${avg}ms frames:${frames} inflight:${inflight}`;
      }
    }

    updateControls();
  }

  async function startSpeechPipeline() {
    try {
      const ok = await ensureBackendReachable();
      if (!ok) throw new Error('Backend not reachable after check.');
    } catch (e) {
      console.error("Health check error:", e);
      throw new Error('Backend not reachable: ' + e.message);
    }

    const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    appState.micStream = stream;
    if (videoEl && videoEl.srcObject) videoEl.srcObject = null;

    const { from } = getEffectiveLangs();
    const sttLang = sttCodeForVoiceLang(from);

    abortInFlight();
    appState.abort = new AbortController();
    _translateCache.clear();

    appState.speechSource = createGoogleSttSource({
      stream,
      lang: sttLang,
      wsUrl: BACKEND_WS_URL,
      onLine: (line) => { handleFinalTranscript(line).catch(() => { }); },
      onStatus: (s) => {
        if (!appState.running) return;
        if (uiStatusText && typeof s === 'string' && s.trim()) uiStatusText.textContent = s;
      },
    });

    await appState.speechSource.start();
  }

  function pauseSpeechPipeline() { appState.speechSource?.pause(); }
  function resumeSpeechPipeline() { appState.speechSource?.resume(); }

  function stopSpeechPipeline() {
    try { appState.speechSource?.stop(); } catch { }
    appState.speechSource = null;
    try { appState.micStream?.getTracks().forEach(t => t.stop()); } catch { }
    appState.micStream = null;
    abortInFlight();
  }

<<<<<<< HEAD
  async function startAslPipeline() {
    try {
      const ok = await ensureBackendReachable();
      if (!ok) throw new Error('Backend not reachable after check.');
    } catch (e) {
      console.error("Health check error:", e);
      throw new Error('Backend not reachable: ' + e.message);
    }

    if (uiStatusText) uiStatusText.textContent = "Starting camera...";
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
    appState.camStream = stream;
    if (videoEl) videoEl.srcObject = stream;
    if (videoEl) await videoEl.play().catch(() => { });

    if (uiStatusText) uiStatusText.textContent = "Negotiating connection (WebRTC)...";
    appState.peerConnection = new RTCPeerConnection({ iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] });
    stream.getTracks().forEach(track => appState.peerConnection.addTrack(track, stream));

    const offer = await appState.peerConnection.createOffer();
    await appState.peerConnection.setLocalDescription(offer);

    await new Promise((resolve) => {
      if (appState.peerConnection.iceGatheringState === 'complete') return resolve();
      appState.peerConnection.onicegatheringstatechange = () => {
        if (appState.peerConnection.iceGatheringState === 'complete') resolve();
      };
      setTimeout(resolve, 2000);
    });

    if (uiStatusText) uiStatusText.textContent = "Handshaking with backend...";
    const finalOffer = appState.peerConnection.localDescription || offer;
    const res = await fetch(`${BACKEND_HTTP_BASE}/offer`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'ngrok-skip-browser-warning': 'true' // Bypass ngrok landing page
      },
      body: JSON.stringify({ sdp: finalOffer.sdp, type: finalOffer.type }),
    });

    if (res.ok) {
      const answer = await res.json();
      await appState.peerConnection.setRemoteDescription(new RTCSessionDescription(answer));
    } else {
      throw new Error("Backend /offer rejected: " + await res.text());
    }

    if (uiStatusText) uiStatusText.textContent = "Opening stream...";
    const res2 = await fetch(`${BACKEND_HTTP_BASE}/start`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'ngrok-skip-browser-warning': 'true' // Bypass ngrok landing page
      },
      body: JSON.stringify({}),
    });
    if (!res2.ok) {
      const errData = await res2.json().catch(() => ({}));
      const errMsg = errData.error || "Unknown Error";
      console.error("Backend /start failed:", res2.status, errMsg);

      const ok = await ensureBackendReachable();
      if (ok) return startAslPipeline(); // Retry with new URL
      throw new Error(`Backend /start rejected (${res2.status}): ${errMsg}`);
    }

    // Replace EventSource with a fetch-based stream reader to support custom headers
    const sseCtrl = new AbortController();
    appState.sseController = sseCtrl;

    (async () => {
      try {
        const response = await fetch(`${BACKEND_HTTP_BASE}/stream`, {
          headers: { 'ngrok-skip-browser-warning': 'true' },
          signal: sseCtrl.signal
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n\n");
          buffer = lines.pop(); // Keep partial line in buffer

          for (const line of lines) {
            if (line.startsWith("event: ")) {
              const eventMatch = line.match(/^event: (.*)\ndata: (.*)$/m);
              if (eventMatch) {
                const eventType = eventMatch[1];
                const eventData = JSON.parse(eventMatch[2]);
                handleSseEvent(eventType, eventData);
              }
            }
          }
        }
      } catch (err) {
        if (err.name !== 'AbortError') console.error("SSE stream error:", err);
      }
    })();
  }

  function handleSseEvent(eventType, data) {
    if (eventType === 'gloss_updated') {
      if (data.gloss_str && data.gloss_str !== "NOTHING") {
        appState.currentGlosses = data.gloss_str;
        if (uiStatusText) {
          uiStatusText.textContent = `Signs: ${data.gloss_str}`;
        }
      }
    } else if (eventType === 'sentence_boundary') {
      if (uiStatusText) {
        const glosses = appState.currentGlosses || "pending";
        appState.lastGlossesBeforeTranslate = glosses;
        // Clear current glosses so we know we are waiting for next sentence
        appState.currentGlosses = '';
        uiStatusText.textContent = `Signs: ${glosses} ➔ Translating...`;
      }
    } else if (eventType === 'translation') {
      if (data.english) {
        captions.appendLine(data.english);
        dirty = true;
        enqueueTts(data.english, 'en');

        // Only update status bar if we haven't already started showing new glosses
        if (uiStatusText && (!appState.currentGlosses || appState.currentGlosses === "NOTHING")) {
          const prevGlosses = appState.lastGlossesBeforeTranslate;
          uiStatusText.textContent = `Signs: ${prevGlosses} ➔ ${data.english}`;

          setTimeout(() => {
            // Only reset if we still haven't started a new bunch of signs
            if (!appState.currentGlosses || appState.currentGlosses === "NOTHING") {
              setStatusForState();
            }
          }, 3500);
        }
      }
    }
  }

  function stopAslPipeline() {
    fetch(`${BACKEND_HTTP_BASE}/stop`, {
      method: 'POST',
      headers: { 'ngrok-skip-browser-warning': 'true' }
    }).catch(() => { });
    if (appState.sseController) {
      appState.sseController.abort();
      appState.sseController = null;
    }
    if (appState.sseSource) {
      appState.sseSource.close();
      appState.sseSource = null;
    }
    if (appState.peerConnection) {
      appState.peerConnection.close();
      appState.peerConnection = null;
    }
    try { appState.camStream && stopStream(appState.camStream, videoEl); } catch { }
    appState.camStream = null;
=======
  async function startAslPipeline(keepCamera = false) {
    if (!keepCamera || !appState.camStream) {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
      appState.camStream = stream;
      if (videoEl) videoEl.srcObject = stream;
      if (videoEl) await videoEl.play().catch(() => { });
    }
    appState.abort = new AbortController();
    appState.aslLastPrediction = '';
    appState.aslLastAt = 0;
    appState.aslPendingStep = false;
    appState.aslFrameBuffer = [];
    appState.aslStats = { sent: 0, completed: 0, droppedBusy: 0, avgLatencyMs: 0, lastFramesPerWindow: 0, apiErrors: 0 };
    appState.aslSkippedTicks = 0;
    appState.aslBackoffUntil = 0;
    appState.aslLastError = '';

    const captureFrameDataUrl = () => {
      if (!videoEl || videoEl.readyState < 2) return '';
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(160, Math.floor(videoEl.videoWidth || 320));
      canvas.height = Math.max(120, Math.floor(videoEl.videoHeight || 240));
      const ctx = canvas.getContext('2d');
      if (!ctx) return '';
      ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
      return canvas.toDataURL('image/jpeg', 0.65);
    };

    const sampleFrame = () => {
      if (!appState.running || appState.mode !== 'asl' || appState.paused) return;
      const ts = Date.now();
      const frame = captureFrameDataUrl();
      if (!frame) return;
      appState.aslFrameBuffer.push({ ts, frame });
      const keepMs = Math.max(4000, getAslWindowMs() * 3);
      appState.aslFrameBuffer = appState.aslFrameBuffer.filter(x => (ts - x.ts) <= keepMs);
    };

    const processStep = async () => {
      if (!appState.running || appState.mode !== 'asl' || appState.paused) return;
      const now = Date.now();
      if (now < appState.aslBackoffUntil) return;
      const windowMs = getAslWindowMs();
      const minConf = getAslMinConfidence();
      let frames = appState.aslFrameBuffer
        .filter(x => (now - x.ts) <= windowMs)
        .map(x => x.frame);

      // Cap payload size to keep request latency bounded on CPU.
      const MAX_FRAMES_PER_WINDOW = 24;
      if (frames.length > MAX_FRAMES_PER_WINDOW) {
        const stride = Math.ceil(frames.length / MAX_FRAMES_PER_WINDOW);
        frames = frames.filter((_, i) => i % stride === 0).slice(-MAX_FRAMES_PER_WINDOW);
      }

      if (!frames.length) return;

      appState.aslBusy = true;
      const started = performance.now();
      appState.aslStats.sent += 1;
      appState.aslStats.lastFramesPerWindow = frames.length;
      try {
        const res = await fetch(`${BACKEND_HTTP_BASE}/api/asl/predict_frames`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          credentials: 'include',
          signal: appState.abort?.signal,
          body: JSON.stringify({ frames, top_k: 3 }),
        });
        if (!res.ok) {
          let detail = `ASL API ${res.status}`;
          try {
            const errData = await res.json();
            if (errData?.detail) detail = String(errData.detail);
          } catch { }
          appState.aslStats.apiErrors += 1;
          appState.aslLastError = detail;
          if (res.status === 503) {
            // Prevent hammering while model is unavailable/loading.
            appState.aslBackoffUntil = Date.now() + 2000;
          }
          if (uiStatusText) uiStatusText.textContent = `ASL error: ${detail}`;
          return;
        }
        const data = await res.json();
        const text = String(data?.prediction || '').trim();
        const confidence = Number(data?.confidence || 0);
        console.log(`[ASL API] Predicted: "${text}" with ${(confidence * 100).toFixed(1)}% confidence. Output: `, data.topK);
        if (!text || confidence < minConf) return;

        const minGap = Math.max(450, Math.floor(windowMs * 0.9));
        if (text === appState.aslLastPrediction && (now - appState.aslLastAt) < minGap) return;
        appState.aslLastPrediction = text;
        appState.aslLastAt = now;
        await handleFinalTranscript(text);
      } catch (err) {
        if (err?.name === 'AbortError') return;
        // keep ASL mode resilient even when backend is warming up
        appState.aslStats.apiErrors += 1;
        appState.aslLastError = 'ASL request failed';
        appState.aslBackoffUntil = Date.now() + 1200;
      } finally {
        const dt = performance.now() - started;
        appState.aslStats.completed += 1;
        appState.aslStats.avgLatencyMs =
          (appState.aslStats.avgLatencyMs * 0.8) + (dt * 0.2);
        appState.aslBusy = false;
        if (appState.aslSkippedTicks > 0) {
          appState.aslStats.droppedBusy += appState.aslSkippedTicks;
          appState.aslSkippedTicks = 0;
        }
        setStatusForState();
        if (appState.aslPendingStep) {
          appState.aslPendingStep = false;
          processStep().catch(() => { });
        }
      }
    };

    let activeApiRequests = 0;

    const tick = async () => {
      if (!appState.running || appState.mode !== 'asl' || appState.paused) return;
      if (activeApiRequests >= 10) {
        if (uiStatusText) uiStatusText.textContent = "ASL Error: Model overloaded. Restarting stream...";
        stopAslPipeline(true);
        setTimeout(() => startAslPipeline(true).catch(() => { }), 1000);
        return;
      }
      activeApiRequests++;
      try {
        await processStep();
      } finally {
        activeApiRequests--;
      }
    };

    const scheduleTick = () => {
      if (!appState.running || appState.mode !== 'asl' || appState.paused) return;
      const stepMs = Math.max(200, getAslStepMs());
      appState.aslTimer = window.setTimeout(() => {
        scheduleTick(); // immediately queue the next tick exactly on time
        tick().catch(() => { }); // fire the API request asynchronously
      }, stepMs);
    };

    const sampleMs = Math.max(40, Math.floor(getAslWindowMs() / 20)); // Ensure ~20 frames per window independently of step hop
    appState.aslFrameSampler = window.setInterval(sampleFrame, sampleMs);
    sampleFrame();
    tick().catch(() => { });
    scheduleTick();
  }

  function stopAslPipeline(keepCamera = false) {
    if (appState.aslTimer) {
      clearTimeout(appState.aslTimer);
      appState.aslTimer = null;
    }
    if (appState.aslFrameSampler) {
      clearInterval(appState.aslFrameSampler);
      appState.aslFrameSampler = null;
    }
    appState.aslFrameBuffer = [];
    if (!keepCamera) {
      try { appState.camStream && stopStream(appState.camStream, videoEl); } catch { }
      appState.camStream = null;
    }
>>>>>>> d2af9830796d042d2c8b9fc07a237d55d9bc6d6f
  }

  async function switchMode(next) {
    if (next === appState.mode) return;

    await stopPipeline();
    appState.mode = next;

    stopTtsNow();

    updateModeUI();
    setStatusForState();
  }

  async function startPipeline() {
    if (appState.busy || appState.running) return;

    const ok = await ensureAuthForVoiceOrPrompt();
    if (!ok) {
      authLoginRedirect();
      return;
    }

    const consentGiven = localStorage.getItem('consentAccepted') === 'true';
    if (!consentGiven) {
      if (modal) modal.style.display = 'flex';
      return;
    }

    try {
      appState.busy = true;
      setStatusForState();

      captions.clearAll();
      dirty = false;
      abortInFlight();
      stopAllMedia();

      stopTtsNow();

      if (appState.mode === 'speech') await startSpeechPipeline();
      else await startAslPipeline();

      appState.running = true;
      appState.paused = false;
      appState.sessionStartedAt = new Date().toISOString();

      setStatusForState();
      playFeedback();
    } catch (err) {
      console.error(err);
      alert('Unable to start: ' + (err?.message || String(err)));
      await stopPipeline();
    } finally {
      appState.busy = false;
      setStatusForState();
    }
  }

  function pausePipeline() {
    if (!appState.running || appState.paused) return;
    if (appState.mode === 'speech') {
      pauseSpeechPipeline();
    } else if (appState.camStream) {
      appState.camStream.getTracks().forEach(t => t.enabled = false);
      if (uiStatusText) uiStatusText.textContent = "Paused (ASL)";
    }
    appState.paused = true;

    stopTtsNow();
    setStatusForState();
  }

  function resumePipeline() {
    if (!appState.running || !appState.paused) return;
    if (appState.mode === 'speech') {
      resumeSpeechPipeline();
    } else if (appState.camStream) {
      appState.camStream.getTracks().forEach(t => t.enabled = true);
      if (uiStatusText) uiStatusText.textContent = "Resumed (ASL)";
    }
    appState.paused = false;
    setStatusForState();
  }

  async function stopPipeline() {
    try {
      abortInFlight();
      stopTtsNow();

      if (appState.mode === 'speech') stopSpeechPipeline();
      else stopAslPipeline();
    } finally {
      stopAllMedia();
      appState.running = false;
      appState.paused = false;
      appState.sessionStartedAt = null;
      setStatusForState();
      playFeedback();
    }
  }

  function saveTranscript() {
    const text = captions.getText();
    if (!text.trim()) { alert('Nothing to save yet.'); return; }

    const now = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    const file = `asl_transcript_${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}_${pad(now.getHours())}-${pad(now.getMinutes())}-${pad(now.getSeconds())}.txt`;

    const blob = new Blob([text], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);

    const a = document.createElement('a');
    a.href = url;
    a.download = file;
    document.body.appendChild(a);
    a.click();

    setTimeout(() => {
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }, 0);

    dirty = false;
    playFeedback();
  }

  async function handleStopRequested() {
    stopTtsNow();

    const text = captions.getText();
    if (text.trim()) addHistoryEntry(text);

    await stopPipeline();
  }

  function clearCaptions() {
    const text = (captions.getText() || '').trim();
    if (!text) return;

    if (confirm('Clear transcript?')) {
      captions.clearAll();
      fetch(`${BACKEND_HTTP_BASE}/clear`, { method: 'POST' }).catch(() => { });
      if (uiStatusText) uiStatusText.textContent = "Transcript cleared. Ready.";
      dirty = false;
      setStatusForState();
    }
  }

  // ---- History menu ----
  if (historyMenuButton && historyMenu) {
    historyMenuButton.addEventListener('click', (e) => {
      e.stopPropagation();
      const isOpen = !historyMenu.classList.contains('hidden');
      closeAllMenus();
      if (!isOpen) historyMenu.classList.remove('hidden');
    });
  }

  if (historyClearAllBtn) {
    historyClearAllBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (!confirm('Clear all saved sessions?')) return;
      saveHistory([]);
      selectedHistoryId = null;
      captions.clearAll();
      renderHistory([]);
      closeAllMenus();
    });
  }

  // ---- Global click to close history menus ----
  document.addEventListener('click', (e) => {
    const target = e.target;
    if (!(target instanceof Element)) return;

    if (
      target.closest('#history-menu-button') ||
      target.closest('#history-menu') ||
      target.closest('.history-item-menu-button') ||
      target.closest('.history-item-menu')
    ) return;

    closeAllMenus();
  });

  // ---- Controls ----
  if (startBtn) startBtn.addEventListener('click', startPipeline);
  if (pauseBtn) pauseBtn.addEventListener('click', pausePipeline);
  if (resumeBtn) resumeBtn.addEventListener('click', resumePipeline);
  if (stopBtn) stopBtn.addEventListener('click', handleStopRequested);
  if (clearBtn) clearBtn.addEventListener('click', clearCaptions);
  if (saveBtn) saveBtn.addEventListener('click', saveTranscript);

  if (modeAslBtn) modeAslBtn.addEventListener('click', () => switchMode('asl'));
  if (modeSpeechBtn) modeSpeechBtn.addEventListener('click', () => switchMode('speech'));

  // ---- Consent modal ----
  if (acceptBtn) {
    acceptBtn.addEventListener('click', () => {
      localStorage.setItem('consentAccepted', 'true');
      if (modal) modal.style.display = 'none';
      startPipeline();
    });
  }
  if (declineBtn) {
    declineBtn.addEventListener('click', () => {
      localStorage.setItem('consentAccepted', 'false');
      if (modal) modal.style.display = 'none';
      captions.appendLine('Permission declined. Cannot start.');
    });
  }

  // ---- Caption size (scoped) ----
  applyCaptionSizeFromStorage();
  if (sizeSlider) {
    sizeSlider.addEventListener('input', () => {
      const size = parseInt(sizeSlider.value, 10);
      captions.setTextSize(size);
      if (sizeLabel) sizeLabel.textContent = `${size}pt`;
      localStorage.setItem(scopedKey(KEY_BASE.CAPTION_SIZE), String(size));
      setStatusForState();
    });
  }

  const handleAslTuningInput = () => {
    updateAslTuningLabels();
  };

  const handleAslTuningChange = () => {
    updateAslTuningLabels();
    persistAslTuning();
    if (appState.running && appState.mode === 'asl') {
      stopAslPipeline(true);
      startAslPipeline(true).catch(() => { });
    }
  };

  if (aslWindowMsInput) {
    aslWindowMsInput.addEventListener('input', handleAslTuningInput);
    aslWindowMsInput.addEventListener('change', handleAslTuningChange);
  }
  if (aslStepMsInput) {
    aslStepMsInput.addEventListener('input', handleAslTuningInput);
    aslStepMsInput.addEventListener('change', handleAslTuningChange);
  }
  if (aslMinConfInput) {
    aslMinConfInput.addEventListener('input', handleAslTuningInput);
    aslMinConfInput.addEventListener('change', handleAslTuningChange);
  }

  // ---- Language prefs (scoped) ----
  loadSavedVoiceLangs();
  updateLanguageUI();
  persistVoiceLangs();

  if (langFromSel) {
    langFromSel.addEventListener('change', () => {
      if (appState.mode !== 'speech') { updateLanguageUI(); return; }
      const v = (langFromSel.value || '').trim();
      appState.voiceFromLang = VOICE_LANG_KEYS.has(v) ? v : 'en';
      persistVoiceLangs();
      setStatusForState();
    });
  }

  if (langToSel) {
    langToSel.addEventListener('change', () => {
      if (appState.mode !== 'speech') { updateLanguageUI(); return; }
      const v = (langToSel.value || '').trim();
      appState.voiceToLang = VOICE_LANG_KEYS.has(v) ? v : 'en';
      persistVoiceLangs();
      setStatusForState();
    });
  }

  // ---- TTS toggle (works like a real button) ----
  setTtsEnabled(loadTtsEnabled(), false);
  updateTtsButtonUI();

  if (ttsToggleBtn) {
    wireTap(ttsToggleBtn, (e) => {
      e.preventDefault();
      e.stopPropagation();
      setTtsEnabled(!tts.enabled, true);
    });
  }

  // ---- Keyboard shortcuts ----
  document.addEventListener('keydown', (ev) => {
    const tag = (ev.target instanceof HTMLElement) ? ev.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;

    if (ev.code === 'Space' || ev.key === ' ') {
      ev.preventDefault();
      if (!appState.running) startPipeline();
      else if (appState.paused) resumePipeline();
      else handleStopRequested();
    }
    if (ev.key === 'p' || ev.key === 'P') {
      if (appState.running && !appState.paused) pausePipeline();
      else if (appState.running && appState.paused) resumePipeline();
    }
    if (ev.key === 'c' || ev.key === 'C') clearCaptions();
  });

  // ---- Before unload ----
  window.addEventListener('beforeunload', (e) => {
    const text = captions.getText();
    if (text.trim()) addHistoryEntry(text);

    if (appState.running) {
      e.preventDefault();
      e.returnValue = '';
      return '';
    }
  });

  // ---- Initial render ----
  onAuthScopeMaybeChanged();
  updateModeUI();
  setStatusForState();
  renderHistory(loadHistory());
});
