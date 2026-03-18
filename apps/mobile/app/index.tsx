import { CameraView, useCameraPermissions } from 'expo-camera';
import { useRouter } from 'expo-router';
import React, { useEffect, useRef, useState } from 'react';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { useTranslations } from './TranslationContext';

import { ExpoSpeechRecognitionModule } from 'expo-speech-recognition';
import TranslationBubble from './components/TranslationBubble';
import useSpeechRecognition from './hooks/useSpeechRecognition';
import BottomControls from './components/BottomControls';

import { RotateCw } from 'lucide-react-native';

import {
  Animated, Clipboard, Dimensions, StyleSheet,
  Text, TouchableOpacity, View
} from 'react-native';
import Svg, { Path } from 'react-native-svg';

const { width } = Dimensions.get('window');

const ASL_BACKEND = (process.env.EXPO_PUBLIC_ASL_BACKEND_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');

type RecordingStatus = 'idle' | 'recording' | 'paused';

function TopBar({ top }: { top?: number }) {
  return (
    <View style={[styles.topBar, top ? { top } : null]}>
      <View style={{ flex: 1 }} />
      <Text style={styles.appName}>SIGN2TEXT</Text>
      <View style={{ flex: 1 }} />
    </View>
  );
}

function CameraBackground({ permission, onRequestPermission, cameraKey, cameraRef, facing, onMountError }:
  { permission: any, onRequestPermission: () => void, cameraKey: number, cameraRef: React.MutableRefObject<any>, facing: 'front' | 'back', onMountError?: (err: any) => void }) {
  // Placeholder while checking permission
  if (!permission || !permission.camera) {
    return <View style={styles.cameraPlaceholder} />;
  }

  // Need both camera and speech permissions
  if (!permission.camera.granted || !permission.speech?.granted) {
    return (
      <View style={[styles.cameraPlaceholder, styles.permissionDeniedContainer]}>
        <Text style={styles.permissionText}>We need your permission to use the camera and speech recognition</Text>
        <TouchableOpacity onPress={onRequestPermission} style={styles.requestButton}>
          <Text style={styles.requestButtonText}>Grant permission</Text>
        </TouchableOpacity>
      </View>
    );
  }

  return (
    // Camera!!!!!!!
    <CameraView
      key={cameraKey}
      ref={(r: any) => (cameraRef.current = r)}
      style={StyleSheet.absoluteFill}
      facing={facing}
      onCameraReady={() => console.log('Camera worky')}
      onMountError={(err: any) => { console.warn('Camera mount error', err); onMountError?.(err); }}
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
  const insets = useSafeAreaInsets();
  const { addTranslation } = useTranslations();

  const [status, setStatus] = useState<RecordingStatus>('idle');
  const [translation, setTranslation] = useState<string>("");
  const intervalRef = useRef<any>(null);
  const aslRequestInFlight = useRef(false);
  const isFlippingCamera = useRef(false);
  const [cameraKey, setCameraKey] = useState(0);
  const cameraRef = useRef<any>(null);
  const mountErrorAttempts = useRef(0);

  const [mode, setMode] = useState<'asl' | 'stt'>('asl');
  const [prevASL, setPrevASL] = useState<string>('');
  const [prevStatus, setPrevStatus] = useState<RecordingStatus>('idle');
  const [fontSize, setFontSize] = useState<number>(20);
  const { sttCombined, recognizing, start: startSTT, stop: stopSTT, requestPermissions: requestSpeechPermissions, clear: clearSTT } = useSpeechRecognition();

  const [facing, setFacing] = useState<'front' | 'back'>('back');
  const [cameraPermission, requestCameraPermission] = useCameraPermissions();
  const [speechPermission, setSpeechPermission] = useState<any>(null);

  const leftGlowAnim = useRef(new Animated.Value(0)).current;
  const rightGlowAnim = useRef(new Animated.Value(0)).current;
  const warningOpacity = useRef(new Animated.Value(0)).current;

  const triggerGlow = (side: 'left' | 'right') => {
    const animValue = side === 'left' ? leftGlowAnim : rightGlowAnim;
    animValue.setValue(0);
    warningOpacity.setValue(0);

    // Animate glow and text simultaneously
    const animations = [
      Animated.sequence([
        Animated.timing(animValue, {
          toValue: 1,
          duration: 300,
          useNativeDriver: true,
        }),
        Animated.timing(animValue, {
          toValue: 0,
          duration: 1000,
          useNativeDriver: true,
        }),
      ])
    ];

    // Only show text if we're actively recording
    if (status === 'recording') {
      animations.push(
        Animated.sequence([
          Animated.timing(warningOpacity, {
            toValue: 1,
            duration: 300,
            useNativeDriver: true,
          }),
          Animated.timing(warningOpacity, {
            toValue: 0,
            duration: 1000,
            useNativeDriver: true,
          }),
        ])
      );
    }

    Animated.parallel(animations).start();
  };

  useEffect(() => {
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

  // Speech recognition handled by useSpeechRecognition() hook

  // Request both camera and speech permissions together
  const requestPermission = async () => {
    try {
      const camRes = await requestCameraPermission?.();
      const speechRes = await requestSpeechPermissions();
      setSpeechPermission(speechRes);
      if (!camRes?.granted || !speechRes?.granted) {
        console.warn('Permissions not granted', camRes, speechRes);
        return;
      }
      console.log('Camera and speech permissions granted');
    } catch (err) {
      console.warn('Error requesting permissions', err);
    }
  };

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
  const handleResume = () => {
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
      if (status === 'paused') setStatus('idle');
    }
  };

  // Flip the dang camera
  const flipCamera = () => {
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
      <TopBar top={insets.top + 12} />

      <View style={styles.cameraContainer} pointerEvents="box-none">
        <CameraBackground
          permission={{ camera: cameraPermission, speech: speechPermission }}
          onRequestPermission={requestPermission}
          cameraKey={cameraKey}
          cameraRef={cameraRef}
          facing={facing}
          onMountError={(err: any) => {
            if (mountErrorAttempts.current < 2) {
              mountErrorAttempts.current++;
              setTimeout(() => setCameraKey(k => k + 1), 40);
            }
          }}
        />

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