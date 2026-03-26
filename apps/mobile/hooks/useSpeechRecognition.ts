import { useEffect, useState } from 'react';
import { ExpoSpeechRecognitionModule, useSpeechRecognitionEvent } from 'expo-speech-recognition';

export default function useSpeechRecognition() {
  const [sttFinal, setSttFinal] = useState<string>('');
  const [sttInterim, setSttInterim] = useState<string>('');
  const [recognizing, setRecognizing] = useState<boolean>(false);

  useEffect(() => {
    // fetch current permissions on mount
    ExpoSpeechRecognitionModule.getPermissionsAsync().catch(() => {});
  }, []);

  useSpeechRecognitionEvent('start', () => setRecognizing(true));
  useSpeechRecognitionEvent('end', () => setRecognizing(false));
  useSpeechRecognitionEvent('result', (event: any) => {
    const res = event.results?.[0];
    const text = res?.transcript ?? '';
    const isFinal = !!res?.isFinal;
    if (isFinal) {
      setSttFinal(prev => (prev ? prev + ' ' : '') + text);
      setSttInterim('');
    } else {
      setSttInterim(text);
    }
  });
  useSpeechRecognitionEvent('error', (event: any) => {
    console.log('Speech error', event);
  });

  const start = async (opts?: { lang?: string }) => {
    try {
      const res = await ExpoSpeechRecognitionModule.requestPermissionsAsync();
      if (!res.granted) {
        console.warn('Speech permissions not granted', res);
        return false;
      }
      // clear previous
      setSttFinal('');
      setSttInterim('');
      ExpoSpeechRecognitionModule.start({ lang: opts?.lang ?? 'en-US', interimResults: true, continuous: true });
      return true;
    } catch (err) {
      console.warn('Failed to start STT', err);
      return false;
    }
  };

  const stop = () => {
    try {
      ExpoSpeechRecognitionModule.stop();
    } catch (err) {
      console.warn('Failed to stop STT', err);
    }
  };

  const clear = () => {
    setSttFinal('');
    setSttInterim('');
  };

  const requestPermissions = async () => {
    try {
      const res = await ExpoSpeechRecognitionModule.requestPermissionsAsync();
      return res;
    } catch (err) {
      console.warn('Permission request failed', err);
      return null;
    }
  };

  const combined = `${sttFinal}${sttFinal && sttInterim ? ' ' : ''}${sttInterim}`.trim();

  return {
    sttFinal,
    sttInterim,
    sttCombined: combined,
    recognizing,
    start,
    stop,
    requestPermissions,
    clear,
  };
}
