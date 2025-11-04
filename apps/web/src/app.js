// app.js
import { stopStream } from './camera.js';
import { initCaptions } from './captions.js';
import { createTextSource } from './textSource.js';

document.addEventListener('DOMContentLoaded', () => {
  const videoEl    = document.getElementById('video');
  const captionsEl = document.getElementById('captions');
  const snapCanvas = document.getElementById('snap');
  const snapCtx    = snapCanvas.getContext('2d', { willReadFrequently: true });

  const startBtn  = document.getElementById('start');
  const pauseBtn  = document.getElementById('pause');
  const resumeBtn = document.getElementById('resume');
  const stopBtn   = document.getElementById('stop');
  const clearBtn  = document.getElementById('clear');
  const saveBtn   = document.getElementById('save');

  const modeAslBtn    = document.getElementById('mode-asl');
  const modeSpeechBtn = document.getElementById('mode-speech');

  const sizeSlider = document.getElementById('captionSize');
  const sizeLabel  = document.getElementById('captionSizeLabel');

  const modal      = document.getElementById('consent-modal');
  const acceptBtn  = document.getElementById('consent-accept');
  const declineBtn = document.getElementById('consent-decline');

  const captions = initCaptions(captionsEl);

  /** @typedef {'speech' | 'asl'} Mode */
  const appState = {
    mode: 'speech',
    running: false,
    paused: false,
    micStream: null,
    camStream: null,
    abort: null,
    busy: false,
    speechSource: null,
  };
  let dirty = false;

  // ===== Backend + capture tuning =====
  const API_BASE       = localStorage.getItem('API_BASE') || 'http://127.0.0.1:8008';
  const ASL_ENDPOINTS  = ['/infer_letter', '/infer-letter', '/infer/letter'];
  const ASL_FPS        = 7;      // try 4 if each request finishes < ~250ms
  const CAP_SIZE       = 320;    // sharper input to the model
  const JPEG_QUALITY   = 0.75;    // fewer artifacts
  const ASL_MIN_CONF   = 0.50;

  // busy-guard (prevents overlapping requests)
  let aslBusy = false;

  // light temporal smoothing
  const SMOOTH_N = 5, SMOOTH_K = 3;
  let predBuf = [];

  let aslTimer = null;
  let lastLetter = '';
  let aslBuffer = '';

  // -------- helpers --------
  async function postFrameToASL(blob, signal) {
    const fd = new FormData();
    fd.append('file', blob, 'frame.jpg');
    for (const path of ASL_ENDPOINTS) {
      try {
        const res = await fetch(`${API_BASE}${path}`, { method: 'POST', body: fd, signal });
        if (res.ok) return await res.json();
      } catch (_) {}
    }
    throw new Error('ASL endpoint not reachable. Check API_BASE or server.');
  }

  function drawSnapshot() {
    const w = videoEl.videoWidth, h = videoEl.videoHeight;
    if (!w || !h) return null;
    snapCanvas.width = CAP_SIZE;
    snapCanvas.height = CAP_SIZE;
    snapCtx.drawImage(videoEl, 0, 0, CAP_SIZE, CAP_SIZE);
    return new Promise(resolve => snapCanvas.toBlob(resolve, 'image/jpeg', JPEG_QUALITY));
  }

  function vote(letter) {
    if (!letter) return null;
    predBuf.push(letter);
    if (predBuf.length > SMOOTH_N) predBuf.shift();
    const tally = {};
    for (const x of predBuf) tally[x] = (tally[x] || 0) + 1;
    let best = '', cnt = 0;
    for (const [k, v] of Object.entries(tally)) if (v > cnt) { best = k; cnt = v; }
    return cnt >= SMOOTH_K ? best : null;
  }

  function applyLetter(letter) {
    const l = String(letter || '').trim();
    if (!l) return;
    const low = l.toLowerCase();
    if (low === 'space' || l === ' ') {
      aslBuffer += ' ';
    } else if (['del','backspace','erase','<'].includes(low)) {
      aslBuffer = aslBuffer.slice(0, -1);
    } else {
      aslBuffer += l;
    }
    captionsEl.textContent = aslBuffer;
    dirty = true;
  }

  function playFeedback() {
    try {
      navigator.vibrate?.(150);
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'square';
      osc.frequency.setValueAtTime(600, ctx.currentTime);
      gain.gain.setValueAtTime(0.05, ctx.currentTime);
      osc.connect(gain).connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.15);
    } catch {}
  }

  function updateControls() {
    startBtn.disabled  = appState.running && !appState.paused;
    pauseBtn.disabled  = !appState.running || appState.paused;
    resumeBtn.disabled = !appState.running || !appState.paused;
    stopBtn.disabled   = !appState.running;
    clearBtn.disabled  = !appState.running && !dirty;
  }

  function updateModeUI() {
    const isSpeech = appState.mode === 'speech';
    modeAslBtn.classList.toggle('active', !isSpeech);
    modeSpeechBtn.classList.toggle('active', isSpeech);
    modeAslBtn.setAttribute('aria-pressed', String(!isSpeech));
    modeSpeechBtn.setAttribute('aria-pressed', String(isSpeech));
    const badge = document.getElementById('modeBadge');
    if (badge) badge.textContent = isSpeech ? 'No ASL' : 'ASL';
  }

  function stopAllMedia() {
    try { appState.micStream?.getTracks().forEach(t => t.stop()); } catch {}
    try { appState.camStream && stopStream(appState.camStream, videoEl); } catch {}
    appState.micStream = null;
    appState.camStream = null;
  }

  function abortInFlight() {
    try { appState.abort?.abort(); } catch {}
    appState.abort = null;
  }

  function setStatusForState() {
    let text;
    if (!appState.running) text = '● Ready';
    else if (appState.paused) text = '■ Paused';
    else text = appState.mode === 'speech' ? '▲ Listening (Speech)' : '▲ Capturing (ASL)';
    captions.setStatus(text);
    updateControls();
  }

  // -------- Speech pipeline --------
  async function startSpeechPipeline() {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    appState.micStream = stream;
    if (videoEl.srcObject) videoEl.srcObject = null;
    appState.speechSource = createTextSource({
      onLine: (line) => { captions.appendLine(line); dirty = true; },
      onStatus: () => {}
    });
    appState.speechSource.start();
  }
  function pauseSpeechPipeline()  { appState.speechSource?.pause(); }
  function resumeSpeechPipeline() { appState.speechSource?.resume(); }
  function stopSpeechPipeline() {
    try { appState.speechSource?.stop(); } catch {}
    appState.speechSource = null;
    try { appState.micStream?.getTracks().forEach(t => t.stop()); } catch {}
    appState.micStream = null;
  }

  // -------- ASL pipeline --------
  async function processOneFrame(signal) {
    if (aslBusy || appState.paused || !appState.running || appState.mode !== 'asl') return;
    const blob = await drawSnapshot();
    if (!blob) return;

    aslBusy = true;
    try {
      const data   = await postFrameToASL(blob, signal);
      const letter = (data.letter ?? data.prediction ?? data.char ?? '').toString();
      const conf   = data.conf ?? data.confidence ?? data.p ?? null;
      if (letter && (conf === null || Number(conf) >= ASL_MIN_CONF)) {
        const stable = vote(letter);
        if (stable && stable !== lastLetter) {
          applyLetter(stable);
          lastLetter = stable;
        }
      }
    } catch (e) {
      console.warn('ASL request failed:', e.message);
    } finally {
      aslBusy = false;
    }
  }

  async function startAslPipeline() {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
    appState.camStream = stream;
    videoEl.srcObject = stream;
    await videoEl.play().catch(() => {});

    aslBuffer = '';
    captionsEl.textContent = '';
    lastLetter = '';
    predBuf = [];

    appState.abort = new AbortController();
    const signal = appState.abort.signal;

    aslTimer = setInterval(() => processOneFrame(signal), 1000 / ASL_FPS);
  }

  function pauseAslPipeline() {
    if (aslTimer) { clearInterval(aslTimer); aslTimer = null; }
  }
  function resumeAslPipeline() {
    if (aslTimer || appState.mode !== 'asl' || !appState.running) return;
    aslTimer = setInterval(() => processOneFrame(appState.abort?.signal), 1000 / ASL_FPS);
  }
  function stopAslPipeline() {
    if (aslTimer) { clearInterval(aslTimer); aslTimer = null; }
    abortInFlight();
    try { appState.camStream && stopStream(appState.camStream, videoEl); } catch {}
    appState.camStream = null;
    lastLetter = '';
    predBuf = [];
  }

  // -------- Controller --------
  async function switchMode(next) {
    if (next === appState.mode) return;
    await stopPipeline();
    appState.mode = next;
    updateModeUI();
    setStatusForState();
  }

  async function startPipeline() {
    if (appState.busy || appState.running) return;
    const consentGiven = localStorage.getItem('consentAccepted') === 'true';
    if (!consentGiven) { modal.style.display = 'flex'; return; }

    try {
      appState.busy = true;
      captions.clearAll();
      dirty = false;
      abortInFlight();
      stopAllMedia();
      if (appState.mode === 'speech') await startSpeechPipeline();
      else await startAslPipeline();
      appState.running = true;
      appState.paused = false;
      setStatusForState();
      playFeedback();
    } catch (err) {
      console.error(err);
      alert('Unable to start: ' + err.message);
      await stopPipeline();
    } finally {
      appState.busy = false;
    }
  }

  function pausePipeline() {
    if (!appState.running || appState.paused) return;
    if (appState.mode === 'speech') pauseSpeechPipeline();
    else pauseAslPipeline();
    appState.paused = true;
    setStatusForState();
  }

  function resumePipeline() {
    if (!appState.running || !appState.paused) return;
    if (appState.mode === 'speech') resumeSpeechPipeline();
    else resumeAslPipeline();
    appState.paused = false;
    setStatusForState();
  }

  async function stopPipeline() {
    if (!appState.running && !appState.micStream && !appState.camStream && !appState.speechSource) {
      abortInFlight();
      stopAllMedia();
      appState.paused = false;
      setStatusForState();
      return;
    }
    try {
      abortInFlight();
      if (appState.mode === 'speech') stopSpeechPipeline();
      else stopAslPipeline();
    } finally {
      stopAllMedia();
      appState.running = false;
      appState.paused = false;
      setStatusForState();
      playFeedback();
    }
  }

  // -------- Save / clear / events --------
  function saveTranscript() {
    const text = captions.getText() || captionsEl.textContent || '';
    if (!text.trim()) { alert('Nothing to save yet.'); return; }
    const now = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    const file = `asl_transcript_${now.getFullYear()}-${pad(now.getMonth()+1)}-${pad(now.getDate())}_${pad(now.getHours())}-${pad(now.getMinutes())}-${pad(now.getSeconds())}.txt`;
    const blob = new Blob([text], { type: 'text/plain' });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href = url; a.download = file; document.body.appendChild(a); a.click();
    setTimeout(() => { document.body.removeChild(a); URL.revokeObjectURL(url); }, 0);
    dirty = false;
    playFeedback();
    if (appState.running) {
      captions.setStatus('Saved');
      setTimeout(() => setStatusForState(), 2000);
    }
  }

  async function handleStopRequested() {
    const hasContent = (captionsEl.textContent || '').trim().length > 0 ||
                       !!captionsEl.querySelector('.list')?.children.length;
    if (hasContent && dirty) {
      const saveIt = confirm('Save transcript before discarding? Click OK to save, Cancel to discard.');
      if (saveIt) { saveTranscript(); }
      else { captions.clearAll(); captionsEl.textContent = ''; dirty = false; }
    }
    await stopPipeline();
  }

  function clearCaptions() {
    const hasContent = (captionsEl.textContent || '').trim().length > 0 ||
                       !!captionsEl.querySelector('.list')?.children.length;
    if (!hasContent) return;
    if (confirm('Clear captions?')) {
      captions.clearAll();
      captionsEl.textContent = '';
      aslBuffer = '';
      dirty = false;
    }
  }

  startBtn.addEventListener('click', startPipeline);
  pauseBtn.addEventListener('click', pausePipeline);
  resumeBtn.addEventListener('click', resumePipeline);
  stopBtn.addEventListener('click', handleStopRequested);
  clearBtn.addEventListener('click', clearCaptions);
  saveBtn.addEventListener('click', saveTranscript);

  modeAslBtn.addEventListener('click', () => switchMode('asl'));
  modeSpeechBtn.addEventListener('click', () => switchMode('speech'));

  acceptBtn.addEventListener('click', () => {
    localStorage.setItem('consentAccepted', 'true');
    modal.style.display = 'none';
    startPipeline();
  });
  declineBtn.addEventListener('click', () => {
    localStorage.setItem('consentAccepted', 'false');
    modal.style.display = 'none';
    captions.appendLine('Camera access declined. Cannot start captions.');
  });

  const savedSize = parseInt(localStorage.getItem('captionSize') || '16', 10);
  sizeSlider.value = savedSize;
  sizeLabel.textContent = `${savedSize}pt`;
  captions.setTextSize(savedSize);

  sizeSlider.addEventListener('input', () => {
    const size = parseInt(sizeSlider.value, 10);
    captions.setTextSize(size);
    sizeLabel.textContent = `${size}pt`;
    localStorage.setItem('captionSize', String(size));
    if (size < 12) captions.setStatus('Small text selected. Consider increasing for readability.');
    else setStatusForState();
  });

  document.addEventListener('keydown', (ev) => {
    const tag = (ev.target instanceof HTMLElement) ? ev.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea') return;
    if (ev.code === 'Space' || ev.key === ' ') { ev.preventDefault(); if (!appState.running || appState.paused) startPipeline(); else handleStopRequested(); }
    if (ev.key === 'p' || ev.key === 'P') { if (appState.running && !appState.paused) pausePipeline(); else if (appState.running && appState.paused) resumePipeline(); }
    if (ev.key === 'c' || ev.key === 'C') clearCaptions();
  });

  window.addEventListener('beforeunload', (e) => {
    const hasContent = (captionsEl.textContent || '').trim().length > 0 ||
                       !!captionsEl.querySelector('.list')?.children.length;
    if (hasContent && appState.running) { e.preventDefault(); e.returnValue = ''; return ''; }
  });

  updateModeUI();
  setStatusForState();
});
