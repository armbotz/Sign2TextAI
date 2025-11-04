// textSource.js

// Simple Web Speech API wrapper used by app.js
export function createTextSource(options = {}) {
  const { lang = 'en-US', onLine, onStatus } = options;
  const SpeechRec =
    window.SpeechRecognition || window.webkitSpeechRecognition || null;

  let recognition = null;
  let running = false;
  let paused = false;
  let fallbackTimer = null;

  const emitLine = (text) => onLine && onLine(text);
  const emitStatus = (s) => onStatus && onStatus(s);

  function setup() {
    if (!SpeechRec) return;
    recognition = new SpeechRec();
    recognition.lang = lang;
    recognition.continuous = true;
    recognition.interimResults = false; // keep only final lines
    recognition.maxAlternatives = 1;

    recognition.onresult = (evt) => {
      for (let i = evt.resultIndex; i < evt.results.length; i++) {
        const res = evt.results[i];
        if (res.isFinal) {
          const text = res[0]?.transcript?.trim();
          if (text) emitLine(text);
        }
      }
    };

    recognition.onstart = () => emitStatus('listening');
    recognition.onspeechstart = () => emitStatus('speaking');
    recognition.onspeechend = () => emitStatus('listening');

    recognition.onerror = (e) => {
      console.error('Speech recognition error:', e);
      emitStatus('error');
    };

    recognition.onend = () => {
      // Chrome fires onend often; auto-restart if running & not paused
      if (running && !paused) {
        try { recognition.start(); } catch {}
      }
    };
  }

  function start() {
    if (running) return;
    running = true;
    paused = false;

    if (SpeechRec) {
      if (!recognition) setup();
      try {
        recognition.start();
        emitStatus('listening');
      } catch (e) {
        console.warn('Speech recognition start failed:', e);
        emitStatus('error');
      }
    } else {
      // Fallback demo text (for browsers without Web Speech API)
      const demo = [
        'Demo mode: Web Speech API not supported.',
        'Sample line appears every few seconds.',
        'Use Chrome/Edge desktop for live speech captions.',
      ];
      let i = 0;
      fallbackTimer = setInterval(() => emitLine(demo[i++ % demo.length]), 2000);
      emitStatus('demo');
    }
  }

  function pause() {
    if (!running || paused) return;
    paused = true;
    if (SpeechRec) {
      try { recognition.stop(); } catch {}
      emitStatus('paused');
    } else {
      if (fallbackTimer) { clearInterval(fallbackTimer); fallbackTimer = null; }
      emitStatus('paused');
    }
  }

  function resume() {
    if (!running || !paused) return;
    paused = false;
    if (SpeechRec) {
      try { recognition.start(); emitStatus('listening'); } catch {}
    } else {
      const demo = [
        'Demo mode: Web Speech API not supported.',
        'Sample line appears every few seconds.',
        'Use Chrome/Edge desktop for live speech captions.',
      ];
      let i = 0;
      fallbackTimer = setInterval(() => emitLine(demo[i++ % demo.length]), 2000);
      emitStatus('demo');
    }
  }

  function stop() {
    if (!running) return;
    running = false;
    paused = false;
    if (SpeechRec) {
      try { recognition.stop(); } catch {}
      emitStatus('stopped');
    } else {
      if (fallbackTimer) { clearInterval(fallbackTimer); fallbackTimer = null; }
      emitStatus('stopped');
    }
  }

  return { start, pause, resume, stop };
}
