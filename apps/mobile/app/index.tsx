import { useRouter, useNavigation } from 'expo-router';
import React, { useEffect, useRef, useState } from 'react';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { useTranslations } from '../context/TranslationContext';

import TranslationBubble from '../components/TranslationBubble';
import useSpeechRecognition from '../hooks/useSpeechRecognition';
import BottomControls from '../components/BottomControls';

import { RotateCw, Settings } from 'lucide-react-native';

import {
  Animated, Clipboard, Dimensions, StyleSheet,
  Text, TouchableOpacity, View
} from 'react-native';
import Svg, { Path } from 'react-native-svg';

// WebRTC & SSE
import { RTCView, MediaStream } from 'react-native-webrtc';
import { initWebRTC, cleanupWebRTC, getBackendUrl, ensureBackendUrlLoaded } from '../services/webrtc';
import EventSource from 'react-native-sse';

<<<<<<< HEAD
const { width } = Dimensions.get('window');
=======
const ASL_BACKEND = (process.env.EXPO_PUBLIC_ASL_BACKEND_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
>>>>>>> d2af9830796d042d2c8b9fc07a237d55d9bc6d6f

type RecordingStatus = 'idle' | 'recording' | 'paused';

function TopBar({ top, onSettings }: { top?: number, onSettings?: () => void }) {
  return (
    <View style={[styles.topBar, top ? { top } : null]}>
      <View style={{ flex: 1, alignItems: 'flex-start' }}>
        {onSettings && (
          <TouchableOpacity style={styles.iconButton} onPress={onSettings}>
            <Settings color="white" size={20} />
          </TouchableOpacity>
        )}
      </View>
      <Text style={styles.appName}>SIGN2TEXT</Text>
      <View style={{ flex: 1 }} />
    </View>
  );
}

function CameraBackground({ stream }: { stream: MediaStream | null }) {
  if (!stream || !RTCView) {
    return (
      <View style={[styles.cameraPlaceholder, styles.permissionDeniedContainer]}>
        <Text style={styles.permissionText}>
          {!RTCView ? "Sign Translation requires a Development Build.\nRunning in Preview Mode." : "Initializing Camera..."}
        </Text>
      </View>
    );
  }

  return (
    <RTCView
      streamURL={stream.toURL()}
      style={StyleSheet.absoluteFill}
      objectFit="cover"
    />
  );
}

// Focus frame with corners and "Sign here" text
function FocusFrame({ status, verticalOffset = 0 }: { status: RecordingStatus, verticalOffset?: number }) {
  return (
    <View style={[styles.focusFrameContainer, verticalOffset ? { transform: [{ translateY: verticalOffset }] } : null]}>
      <View style={[styles.focusFrame, status === 'recording' ? styles.focusFrameActive : styles.focusFrameIdle]}>
        <View style={[styles.corner, styles.cornerTL]} />
        <View style={[styles.corner, styles.cornerTR]} />
        <View style={[styles.corner, styles.cornerBL]} />
        <View style={[styles.corner, styles.cornerBR]} />

        {status === 'idle' && (
          <Text style={styles.signHere}>Sign here</Text>
        )}
      </View>
    </View>
  );
}

// TranslationBubble moved to ./components/TranslationBubble

// BottomControls component moved to ./components/BottomControls

// Main Screen
export default function CameraScreen() {
  const router = useRouter();
  const navigation = useNavigation();
  const [isFocused, setIsFocused] = useState(true);

  useEffect(() => {
    const unsubscribe = navigation.addListener('focus', () => setIsFocused(true));
    const unsubscribeBlur = navigation.addListener('blur', () => setIsFocused(false));
    return () => {
      unsubscribe();
      unsubscribeBlur();
    };
  }, [navigation]);
  const insets = useSafeAreaInsets();
  const { addTranslation } = useTranslations();

  const [status, setStatus] = useState<RecordingStatus>('idle');
  const [translation, setTranslation] = useState<string>("");
<<<<<<< HEAD
  const [pendingAsl, setPendingAsl] = useState<string>("");
  const [isTranslatingAsl, setIsTranslatingAsl] = useState<boolean>(false);
  const [localStream, setLocalStream] = useState<MediaStream | null>(null);
=======
  const intervalRef = useRef<any>(null);
  const aslRequestInFlight = useRef(false);
  const isFlippingCamera = useRef(false);
  const [cameraKey, setCameraKey] = useState(0);
  const cameraRef = useRef<any>(null);
  const mountErrorAttempts = useRef(0);
>>>>>>> d2af9830796d042d2c8b9fc07a237d55d9bc6d6f

  const [mode, setMode] = useState<'asl' | 'stt'>('asl');
  const [prevASL, setPrevASL] = useState<string>('');
  const [prevStatus, setPrevStatus] = useState<RecordingStatus>('idle');
  const [fontSize, setFontSize] = useState<number>(20);
  const { sttCombined, recognizing, start: startSTT, stop: stopSTT, clear: clearSTT } = useSpeechRecognition();

  const [facing, setFacing] = useState<'front' | 'back'>('front');

  const leftGlowAnim = useRef(new Animated.Value(0)).current;
  const rightGlowAnim = useRef(new Animated.Value(0)).current;
  const warningOpacity = useRef(new Animated.Value(0)).current;

  // Render glow functionality
  const triggerGlow = (side: 'left' | 'right') => {
    const animValue = side === 'left' ? leftGlowAnim : rightGlowAnim;
    animValue.setValue(0);
    warningOpacity.setValue(0);

    const animations = [
      Animated.sequence([
        Animated.timing(animValue, { toValue: 1, duration: 300, useNativeDriver: true }),
        Animated.timing(animValue, { toValue: 0, duration: 1000, useNativeDriver: true }),
      ])
    ];

    if (status === 'recording') {
      animations.push(Animated.sequence([
        Animated.timing(warningOpacity, { toValue: 1, duration: 300, useNativeDriver: true }),
        Animated.timing(warningOpacity, { toValue: 0, duration: 1000, useNativeDriver: true }),
      ]));
    }
    Animated.parallel(animations).start();
  };

  // WebRTC & SSE Initialization
  useEffect(() => {
<<<<<<< HEAD
    let es: EventSource | null = null;
    let mounted = true;

    const setup = async () => {
      await ensureBackendUrlLoaded();
      cleanupWebRTC();
      const stream = await initWebRTC(facing === 'front');
      if (mounted) setLocalStream(stream);

      es = new EventSource(`${getBackendUrl()}/stream`, {
        headers: { 'ngrok-skip-browser-warning': 'true' }
      });

      es.addEventListener('open', () => console.log("✅ SSE Stream Opened!"));
      es.addEventListener('error', () => console.error("❌ SSE Stream Error"));

      es.addEventListener('gloss_updated' as any, (event: any) => {
        try {
          const data = JSON.parse(event.data);
          if (mounted && data.gloss_str !== undefined) {
            setPendingAsl(data.gloss_str === "NOTHING" ? "" : data.gloss_str);
          }
        } catch { }
      });

      es.addEventListener('sentence_boundary' as any, (event: any) => {
        if (mounted) {
          setIsTranslatingAsl(true);
          setPendingAsl("");
        }
      });

      es.addEventListener('translation' as any, (event: any) => {
        try {
          const data = JSON.parse(event.data);
          if (mounted && data.english) {
            setTranslation(prev => (prev ? prev + " " + data.english : data.english));
            setIsTranslatingAsl(false);
          }
        } catch { }
      });
    };
=======
    ExpoSpeechRecognitionModule.getPermissionsAsync()
      .then(res => setSpeechPermission(res))
      .catch(err => console.warn('Speech permission check failed', err));
  }, []);

  const predictAslFrame = async () => {
    if (aslRequestInFlight.current) return;
    if (isFlippingCamera.current) return;
    if (mode !== 'asl' || status !== 'recording') return;
    if (!cameraRef.current?.takePictureAsync) return;

    aslRequestInFlight.current = true;
    try {
      const pic = await cameraRef.current.takePictureAsync({
        quality: 0.45,
        base64: false,
        skipProcessing: true,
      });
      if (!pic?.uri) return;

      const form = new FormData();
      form.append('file', {
        uri: pic.uri,
        name: `asl_${Date.now()}.jpg`,
        type: 'image/jpeg',
      } as any);
      form.append('top_k', '3' as any);

      const res = await fetch(`${ASL_BACKEND}/api/asl/predict`, {
        method: 'POST',
        body: form,
      });
      if (!res.ok) return;
      const data = await res.json();
      const text = String(data?.prediction || '').trim();
      if (!text) return;
      setTranslation(prev => prev ? `${prev} ${text}` : text);
    } catch (err) {
      console.warn('ASL predict failed', err);
    } finally {
      aslRequestInFlight.current = false;
    }
  };

  useEffect(() => {
    if (intervalRef.current) clearInterval(intervalRef.current);
    if (!(mode === 'asl' && status === 'recording')) return;

    intervalRef.current = setInterval(() => {
      predictAslFrame().catch(() => { });
    }, 1800);

    predictAslFrame().catch(() => { });
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [mode, status, cameraKey]);
>>>>>>> d2af9830796d042d2c8b9fc07a237d55d9bc6d6f

    if (!isFocused) return;

    setup();

    return () => {
      mounted = false;
      cleanupWebRTC();
      if (es) {
        es.removeAllEventListeners();
        es.close();
      }
    };
  }, [facing, isFocused]);

  // Send starts and stops to the backend API when mode changes
  useEffect(() => {
    if (status === 'recording') {
      fetch(`${getBackendUrl()}/start`, {
        method: 'POST',
        body: '{}',
        headers: {
          'Content-Type': 'application/json',
          'ngrok-skip-browser-warning': 'true'
        }
      }).catch(() => { });
    } else if (status === 'paused' || status === 'idle') {
      fetch(`${getBackendUrl()}/stop`, {
        method: 'POST',
        headers: { 'ngrok-skip-browser-warning': 'true' }
      }).catch(() => { });
    }
  }, [status]);

  // STT start/stop are handled by the hook

  // Mode switch handler (auto-start STT when entering STT)
  const handleModeChange = (next: 'asl' | 'stt') => {
    if (next === mode) return;
    if (next === 'stt') {
      // Save ASL state, pause/clear current translation
      setPrevASL(translation);
      setPrevStatus(status);
      setTranslation('');
      setStatus('paused');
      setMode('stt');
    } else {
      // Switching back to ASL: stop STT and restore previous ASL text/state
      stopSTT();
      setMode('asl');
      setTranslation(prevASL);
      setStatus(prevStatus);
    }
  };

  const handleStart = () => { setStatus('recording'); };
  const handleStop = () => {
    if (mode === 'stt') stopSTT();
    setStatus('idle');
  };
  const handlePause = () => {
    if (mode === 'stt') stopSTT();
    setStatus('paused');
  };
  const handleResume = async () => {
    // If we're not connected (no stream), try to re-initiate
    if (!localStream) {
      cleanupWebRTC();
      const stream = await initWebRTC(facing === 'front');
      setLocalStream(stream);
    }
    if (mode === 'stt') {
      startSTT();
    }
    setStatus('recording');
  };

  const handleCopy = () => Clipboard.setString(mode === 'asl' ? translation : sttCombined);

  const handleClear = () => {
    if (mode === 'stt') {
      clearSTT();
    } else {
      setTranslation('');
      setPendingAsl('');
      setIsTranslatingAsl(false);
      fetch(`${getBackendUrl()}/clear`, {
        method: 'POST',
        headers: { 'ngrok-skip-browser-warning': 'true' }
      }).catch(() => { });
      if (status === 'paused') setStatus('idle');
    }
  };

  // Flip the dang camera
  const flipCamera = () => {
<<<<<<< HEAD
    setFacing(f => (f === 'front' ? 'back' : 'front'));
=======
    if (isFlippingCamera.current) return;
    isFlippingCamera.current = true;
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    // Stop in-flight ASL capture attempts while CameraView remounts.
    aslRequestInFlight.current = false;
    cameraRef.current = null;

    setFacing(f => {
      const next = f === 'front' ? 'back' : 'front';
      setCameraKey(k => k + 1);
      return next;
    });
    setTimeout(() => {
      isFlippingCamera.current = false;
    }, 450);
>>>>>>> d2af9830796d042d2c8b9fc07a237d55d9bc6d6f
  };

  // Save translation text
  // Pls add like an animation or popup or something
  const handleSaveAction = () => {
    if (mode === 'stt') {
      addTranslation(sttCombined);
    } else {
      addTranslation(translation);
    }
  };

  return (
    <View style={styles.screenContainer}>
      <TopBar top={insets.top + 12} onSettings={() => router.push('/settings' as any)} />

      <View style={styles.cameraContainer} pointerEvents="box-none">
        <CameraBackground stream={localStream} />

        <Animated.View style={[styles.glowOverlay, styles.glowLeft, {
          opacity: leftGlowAnim.interpolate({ inputRange: [0, 1], outputRange: [0, 0.7] }),
          transform: [{ scaleX: leftGlowAnim.interpolate({ inputRange: [0, 1], outputRange: [1, 1.25] }) }]
        }]} pointerEvents="none">
          <Svg height="100%" width="100%" viewBox="0 0 100 100" preserveAspectRatio="none">
            <Path d="M0,0 L30,0 Q100,50 30,100 L0,100 Z" fill="#e4bb08" />
          </Svg>
        </Animated.View>
        <Animated.View style={[styles.glowOverlay, styles.glowRight, {
          opacity: rightGlowAnim.interpolate({ inputRange: [0, 1], outputRange: [0, 0.7] }),
          transform: [{ scaleX: rightGlowAnim.interpolate({ inputRange: [0, 1], outputRange: [1, 1.25] }) }]
        }]} pointerEvents="none">
          <Svg height="100%" width="100%" viewBox="0 0 100 100" preserveAspectRatio="none">
            <Path d="M100,0 L70,0 Q0,50 70,100 L100,100 Z" fill="#e4bb08" />
          </Svg>
        </Animated.View>

        <Animated.View style={[styles.warningContainer, { opacity: warningOpacity }]} pointerEvents="none">
          <Text style={styles.noPersonDetected}>No person detected</Text>
        </Animated.View>

        <View style={styles.debugButtonsContainer} pointerEvents="box-none">
          <TouchableOpacity style={styles.debugButton} onPress={() => triggerGlow('left')}>
            <Text style={styles.debugButtonText}>L</Text>

          </TouchableOpacity>
          <TouchableOpacity style={styles.debugButton} onPress={() => triggerGlow('right')}>
            <Text style={styles.debugButtonText}>R</Text>
          </TouchableOpacity>
        </View>

        <TouchableOpacity style={[styles.flipButton, { top: insets.top + 12 }]} onPress={flipCamera}>
          <RotateCw color="white" size={22} />
        </TouchableOpacity>

        <FocusFrame status={status} verticalOffset={-(insets.top + 40)} />

        <TranslationBubble
          translation={translation}
          pendingAsl={pendingAsl}
          isTranslatingAsl={isTranslatingAsl}
          status={status}
          onCopy={handleCopy}
          onSave={handleSaveAction}
          onClear={handleClear}
          bottomOffset={insets.bottom + 152}
          mode={mode}
          onModeChange={handleModeChange}
          sttTranscript={sttCombined}
          recognizing={recognizing}
          fontSize={fontSize}
          onFontSizeChange={(n: number) => setFontSize(Math.round(n))}
        />
      </View>

      <BottomControls
        status={status}
        onStart={handleStart}
        onStop={handleStop}
        onPause={handlePause}
        onResume={handleResume}
        onSettings={() => router.push('/settings' as any)}
        onSaved={() => router.push('/saved')}
        bottomInset={insets.bottom}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  screenContainer: { flex: 1, backgroundColor: '#111827' },
  topBar: { position: 'absolute', top: 60, left: 0, right: 0, zIndex: 20, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', paddingHorizontal: 20 },
  iconButton: { width: 40, height: 40, borderRadius: 20, backgroundColor: 'rgba(0,0,0,0.4)', alignItems: 'center', justifyContent: 'center', borderWidth: 1, borderColor: 'rgba(255,255,255,0.1)' },
  appName: { color: 'white', fontWeight: 'bold', fontSize: 14, letterSpacing: 2 },

  cameraContainer: { flex: 1, position: 'relative', backgroundColor: '#1f2937', overflow: 'hidden' },
  cameraPlaceholder: { ...StyleSheet.absoluteFillObject, opacity: 0.3 },

  focusFrameContainer: { ...StyleSheet.absoluteFillObject, justifyContent: 'center', alignItems: 'center' },
  focusFrame: { width: width * 0.7, height: width * 0.7, borderRadius: 24, borderWidth: 0, justifyContent: 'center', alignItems: 'center' },
  focusFrameActive: { borderColor: 'transparent' },
  focusFrameIdle: { borderColor: 'transparent' },

  corner: { position: 'absolute', width: 20, height: 20, borderColor: 'white', opacity: 0.5 },
  cornerTL: { top: 0, left: 0, borderTopWidth: 4, borderLeftWidth: 4, borderTopLeftRadius: 12 },
  cornerTR: { top: 0, right: 0, borderTopWidth: 4, borderRightWidth: 4, borderTopRightRadius: 12 },
  cornerBL: { bottom: 0, left: 0, borderBottomWidth: 4, borderLeftWidth: 4, borderBottomLeftRadius: 12 },
  cornerBR: { bottom: 0, right: 0, borderBottomWidth: 4, borderRightWidth: 4, borderBottomRightRadius: 12 },
  signHere: { color: 'rgba(255,255,255,0.5)', fontSize: 12, fontWeight: '500' },
  translationBubble: { position: 'absolute', bottom: 160, left: 16, right: 16, backgroundColor: 'rgba(28, 28, 44, 0.7)', borderRadius: 16, padding: 16, borderWidth: 1, borderColor: 'rgba(255,255,255,0.1)', zIndex: 1100 },
  bubbleHeader: { flexDirection: 'row', justifyContent: 'space-between', marginBottom: 8 },
  bubbleTitle: { color: '#9ca3af', fontSize: 10, fontWeight: 'bold', letterSpacing: 1 },
  bubbleActions: { flexDirection: 'row', gap: 12 },
  actionIcon: { padding: 4 },
  translationText: { color: 'white', fontSize: 18, fontWeight: '500', lineHeight: 24 },
  placeholderText: { color: 'rgba(255,255,255,0.3)', fontStyle: 'italic' },
  cursor: { width: 8, height: 20, backgroundColor: '#ffffffff', marginBottom: -4 },
  sliderContainer: { marginTop: 12, flexDirection: 'row', alignItems: 'center' },
  sliderValue: { color: '#9ca3af', marginLeft: 12, width: 56, textAlign: 'right', fontWeight: '600' },

  bottomControls: { position: 'absolute', left: 0, right: 0, bottom: 0, height: 140, backgroundColor: 'rgba(28, 28, 44, 0.7)', borderTopLeftRadius: 30, borderTopRightRadius: 30, alignItems: 'center', justifyContent: 'center', zIndex: 999 },
  bottomButtons: { position: 'absolute', top: 12, left: 16, right: 16, flexDirection: 'row', alignItems: 'center', zIndex: 41 },

  permissionDeniedContainer: { position: 'absolute', left: 0, right: 0, top: 0, bottom: 0, justifyContent: 'center', alignItems: 'center', backgroundColor: '#000000', zIndex: 2000, elevation: 20 },
  permissionText: { color: 'white', fontSize: 14, paddingHorizontal: 24, textAlign: 'center' },
  requestButton: { marginTop: 12, backgroundColor: '#2563eb', paddingHorizontal: 16, paddingVertical: 8, borderRadius: 8 },
  requestButtonText: { color: 'white', fontWeight: '600' },

  startButton: { alignItems: 'center' },
  startButtonInner: { width: 80, height: 80, borderRadius: 40, backgroundColor: 'transparent', borderWidth: 4, borderColor: '#ffffffff', alignItems: 'center', justifyContent: 'center', marginBottom: 8 },

  flipButton: { position: 'absolute', right: 16, paddingVertical: 8, paddingHorizontal: 10, backgroundColor: 'rgba(0,0,0,0.35)', borderRadius: 12, zIndex: 1200, alignItems: 'center', justifyContent: 'center' },

  recordDot: { width: 64, height: 64, borderRadius: 32, backgroundColor: '#ffffffff' },
  startLabel: { color: '#9ca3af', fontSize: 12, fontWeight: '600', letterSpacing: 1 },
  activeControls: { flexDirection: 'row', gap: 48, alignItems: 'center' },
  controlGroup: { alignItems: 'center', gap: 8 },
  stopButton: { width: 56, height: 56, borderRadius: 28, backgroundColor: '#1f2937', borderWidth: 1, borderColor: '#374151', alignItems: 'center', justifyContent: 'center' },
  pauseButton: { width: 80, height: 80, borderRadius: 40, backgroundColor: 'white', alignItems: 'center', justifyContent: 'center' },
  controlLabel: { color: '#6b7280', fontSize: 10, fontWeight: '600', letterSpacing: 0.5 },

  glowOverlay: { position: 'absolute', top: 0, bottom: 0, width: 60, zIndex: 10, backgroundColor: 'transparent' },
  glowLeft: { left: -10, },
  glowRight: { right: -10, },
  warningContainer: { position: 'absolute', top: '50%', left: 0, right: 0, alignItems: 'center', zIndex: 15 },
  debugButtonsContainer: { position: 'absolute', left: 0, right: 0, top: '40%', flexDirection: 'row', justifyContent: 'space-between', paddingHorizontal: 16, zIndex: 100, },
  debugButton: { backgroundColor: 'rgba(0,0,0,0.6)', width: 44, height: 44, borderRadius: 22, alignItems: 'center', justifyContent: 'center', borderWidth: 1, borderColor: 'rgba(255,255,255,0.3)', },
  debugButtonText: { color: 'white', fontSize: 16, fontWeight: 'bold', },
  noPersonDetected: { color: 'white', fontSize: 16, fontWeight: 'bold', },
});