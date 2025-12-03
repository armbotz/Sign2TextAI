import { CameraView, useCameraPermissions } from 'expo-camera';
import { useRouter } from 'expo-router';
import React, { useEffect, useRef, useState } from 'react';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { useTranslations } from './TranslationContext';

import {
  Copy,
  History, Pause, Play,
  RotateCw,
  Save, Settings, Square, Trash2
} from 'lucide-react-native';

import {
  Clipboard, Dimensions, StyleSheet,
  Text, TouchableOpacity, View
} from 'react-native';

const { width } = Dimensions.get('window');

const MOCK_WORDS: string[] = [
  "Can", "you", "get", "the", "door.",
  "The", "moon", "fell", "again.",
  "There", "are", "no", "more", "hotdogs.",
  "I", "think", "I", "left", "the", "oven", "on."
];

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

function CameraBackground({ permission, onRequestPermission, cameraKey, cameraRef, facing, onMountError } :
                          { permission: any, onRequestPermission: () => void, cameraKey: number, cameraRef: React.MutableRefObject<any>, facing: 'front' | 'back', onMountError?: (err:any) => void}) {
  // Placeholder while checking permission
  if (!permission) {
    return <View style={styles.cameraPlaceholder}/>;
  }

  // Please grant me permission please please
  if (!permission.granted) {
    return (
      <View style={[styles.cameraPlaceholder, styles.permissionDeniedContainer]}>
        <Text style={styles.permissionText}>We need your permission to show the camera</Text>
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
      ref={(r:any) => (cameraRef.current = r)}
      style={StyleSheet.absoluteFill}
      facing={facing}
      onCameraReady={() => console.log('Camera worky')}
      onMountError={(err:any) => { console.warn('Camera mount error', err); onMountError?.(err); }}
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

// Translation bubble
function TranslationBubble({ translation, status, onCopy, onSave, onClear, bottomOffset }: 
                          { translation: string; status: RecordingStatus; onCopy: () => void; onSave: () => void; onClear: () => void; bottomOffset?: number }) {
  if (!translation && status === 'idle') return null;
  return (
    <View style={[styles.translationBubble, bottomOffset ? { bottom: bottomOffset } : null]}>
      <View style={styles.bubbleHeader}>
        <Text style={styles.bubbleTitle}>TRANSLATION</Text>
        <View style={styles.bubbleActions}>
           <TouchableOpacity onPress={onCopy} style={styles.actionIcon}><Copy size={16} color="#ccc" /></TouchableOpacity>
           <TouchableOpacity onPress={onSave} style={styles.actionIcon}><Save size={16} color="#ccc" /></TouchableOpacity>
           <TouchableOpacity onPress={onClear} style={styles.actionIcon}><Trash2 size={16} color="#ccc" /></TouchableOpacity>
        </View>
      </View>
      <Text style={styles.translationText}>
        {translation}
        {status === 'recording' && <View style={styles.cursor} />}
        {!translation && <Text style={styles.placeholderText}>Waiting for ASL...</Text>}
      </Text>
    </View>
  );
}

// Bottom control buttons
function BottomControls({ status, onStart, onStop, onPause, onResume, onSettings, onSaved, bottomInset }:
                        { status: RecordingStatus; onStart: () => void; onStop: () => void; onPause: () => void; onResume: () => void; onSettings?: () => void; onSaved?: () => void; bottomInset?: number; }) {
  const dynHeight = 140 + (bottomInset ?? 0);
  return (
    <View style={[styles.bottomControls, { bottom: 0, height: dynHeight, paddingBottom: bottomInset ?? 0 }]}> 

      {/* Settings and Saved translations button */}
      <View style={styles.bottomButtons}>
        <TouchableOpacity onPress={onSettings} style={styles.iconButton}>
          <Settings color="white" size={20} />
        </TouchableOpacity>
        <View style={{ flex: 1 }} />
        <TouchableOpacity onPress={onSaved} style={styles.iconButton}>
          <History color="white" size={20} />
        </TouchableOpacity>
      </View>
      
      {/* When not translating (not on pause) */}
      {status === 'idle' ? (

        // Start button
        <TouchableOpacity onPress={onStart} style={styles.startButton} hitSlop={{ top: 12, bottom: 12, left: 12, right: 12 }}>
           <View style={styles.startButtonInner}>
              <View style={styles.recordDot} />
           </View>
           <Text style={styles.startLabel}>START</Text>
        </TouchableOpacity>
      ) : (

        // When translating or paused
        <View style={styles.activeControls}>

          {/* Stop Button */}
           <View style={styles.controlGroup}>
             <TouchableOpacity onPress={onStop} style={styles.stopButton}>
               <Square fill="white" color="white" size={20} />
             </TouchableOpacity>
             <Text style={styles.controlLabel}>STOP</Text>
           </View>

          {/* Play/Pause Button */}
           <View style={styles.controlGroup}>
             <TouchableOpacity onPress={status === 'paused' ? onResume : onPause} style={styles.pauseButton}>
               {status === 'paused' ? (
                 <Play fill="black" color="black" size={32} style={{ marginLeft: 4 }} />
               ) : (
                 <Pause fill="black" color="black" size={32} />
               )}
             </TouchableOpacity>
             <Text style={styles.controlLabel}>{status === 'paused' ? 'RESUME' : 'PAUSE'}</Text>
           </View>
        </View>
      )}
    </View>
  );
}

// Main Screen
export default function CameraScreen() {
  const router = useRouter();
  const insets = useSafeAreaInsets();
  
  const { addTranslation } = useTranslations();

  const [status, setStatus] = useState<RecordingStatus>('idle');
  const [translation, setTranslation] = useState<string>("");
  const intervalRef = useRef<any>(null);
  const [cameraKey, setCameraKey] = useState(0);
  const cameraRef = useRef<any>(null);
  const mountErrorAttempts = useRef(0);

  const [facing, setFacing] = useState<'front'|'back'>('back');
  const [permission, requestPermission] = useCameraPermissions();

  useEffect(() => {
    if (status === 'recording') {
      intervalRef.current = setInterval(() => {
        const randomWord = MOCK_WORDS[Math.floor(Math.random() * MOCK_WORDS.length)];
        setTranslation(prev => prev + (prev ? " " : "") + randomWord);
      }, 1500);
    } else {
      if (intervalRef.current) clearInterval(intervalRef.current);
    }
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [status]);

  const handleStart = () => { setStatus('recording'); };
  const handleStop = () => { setStatus('idle'); };
  const handlePause = () => setStatus('paused');
  const handleResume = () => setStatus('recording');
  
  const handleCopy = () => Clipboard.setString(translation);
  
  const handleClear = () => {
    setTranslation("");
    if (status === 'paused') setStatus('idle');
  };

  // Flip the dang camera
  const flipCamera = () => {
    setFacing(f => {
      const next = f === 'front' ? 'back' : 'front';
      setCameraKey(k => k + 1);
      return next;
    });
  };

  // Save translation text
  // Pls add like an animation or popup or something
  const handleSaveAction = () => {
    addTranslation(translation);
  };

  return (
    <View style={styles.screenContainer}>
      <TopBar top={insets.top + 12} />

      <View style={styles.cameraContainer} pointerEvents="box-none">
        <CameraBackground 
          permission={permission} 
          onRequestPermission={requestPermission} 
          cameraKey={cameraKey} 
          cameraRef={cameraRef} 
          facing={facing}
          onMountError={(err:any) => {
            if (mountErrorAttempts.current < 2) {
              mountErrorAttempts.current++;
              setTimeout(() => setCameraKey(k => k + 1), 40);
            }
          }}
        />
        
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
  
  bottomControls: { position: 'absolute', left: 0, right: 0, bottom: 0, height: 140, backgroundColor: 'rgba(28, 28, 44, 0.7)', borderTopLeftRadius: 30, borderTopRightRadius: 30, alignItems: 'center', justifyContent: 'center', zIndex: 999 },
  bottomButtons: { position: 'absolute', top: 12, left: 16, right: 16, flexDirection: 'row', alignItems: 'center', zIndex: 41 },
  
  permissionDeniedContainer: { justifyContent: 'center', alignItems: 'center', backgroundColor: '#000000' },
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
});