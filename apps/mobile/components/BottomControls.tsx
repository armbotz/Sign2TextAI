import React, { useState } from 'react';
import { Text, TouchableOpacity, View, StyleSheet, Modal, Image, Pressable } from 'react-native';
import { History, Pause, Play, Square, ScanQrCode } from 'lucide-react-native';

type RecordingStatus = 'idle' | 'recording' | 'paused';

export default function BottomControls({ status, onStart, onStop, onPause, onResume, onSettings, onSaved, bottomInset }:
  { status: RecordingStatus; onStart: () => void; onStop: () => void; onPause: () => void; onResume: () => void; onSettings?: () => void; onSaved?: () => void; bottomInset?: number; }) {
  const [showQR, setShowQR] = useState(false);
  const dynHeight = 140 + (bottomInset ?? 0);
  return (
    <View style={[styles.bottomControls, { bottom: 0, height: dynHeight, paddingBottom: bottomInset ?? 0 }]}> 

      {/* Settings and Saved translations button (only when idle) */}
      {status === 'idle' && (
        <View style={styles.bottomButtons} pointerEvents="box-none">
          <TouchableOpacity onPress={() => setShowQR(true)} style={styles.iconButton} accessibilityLabel="Show QR code">
            <ScanQrCode color="white" size={30} />
          </TouchableOpacity>
          <View style={{ flex: 1 }} />
          <TouchableOpacity onPress={onSaved} style={styles.iconButton} accessibilityLabel="Saved translations">
            <History color="white" size={30} />
          </TouchableOpacity>
        </View>
      )}

      <Modal visible={showQR} transparent animationType="fade" onRequestClose={() => setShowQR(false)}>
        <View style={styles.modalOverlay}>
          <View style={styles.modalContent}>
            <Image source={require('../../assets/images/adobe-express-qr-code_4.png')} style={styles.modalImage} resizeMode="contain" accessibilityLabel="QR code" />
            <Pressable onPress={() => setShowQR(false)} style={styles.modalCloseButton}>
              <Text style={styles.modalCloseText}>Close</Text>
            </Pressable>
          </View>
        </View>
      </Modal>
      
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

const styles = StyleSheet.create({
  bottomControls: { position: 'absolute', left: 0, right: 0, bottom: 0, height: 140, backgroundColor: 'rgba(28, 28, 44, 0.7)', borderTopLeftRadius: 30, borderTopRightRadius: 30, alignItems: 'center', justifyContent: 'center', zIndex: 999 },
  bottomButtons: { position: 'absolute', top: '42%', left: '12%', right: '12%', flexDirection: 'row', alignItems: 'center', zIndex: 41, transform: [{ translateY: -30 }] },
  
  iconButton: { width: 60, height: 60, borderRadius: 30, backgroundColor: 'rgba(0,0,0,0.4)', alignItems: 'center', justifyContent: 'center', borderWidth: 1, borderColor: 'rgba(255,255,255,0.1)' },
  
  startButton: { alignItems: 'center', zIndex: 60 },
  startButtonInner: { width: 80, height: 80, borderRadius: 40, backgroundColor: 'transparent', borderWidth: 4, borderColor: '#ffffffff', alignItems: 'center', justifyContent: 'center', marginBottom: 8},
  
  recordDot: { width: 64, height: 64, borderRadius: 32, backgroundColor: '#ffffffff' },
  startLabel: { color: '#9ca3af', fontSize: 12, fontWeight: '600', letterSpacing: 1 },
  
  // Buttons for stop, pause, resume
  activeControls: { flexDirection: 'row', gap: 48, alignItems: 'center' },
  controlGroup: { alignItems: 'center', gap: 8 },
  stopButton: { width: 56, height: 56, borderRadius: 28, backgroundColor: '#1f2937', borderWidth: 1, borderColor: '#374151', alignItems: 'center', justifyContent: 'center' },
  pauseButton: { width: 80, height: 80, borderRadius: 40, backgroundColor: 'white', alignItems: 'center', justifyContent: 'center' },
  
  // Text for stop, pause, resume
  controlLabel: { color: '#6b7280', fontSize: 10, fontWeight: '600', letterSpacing: 0.5 },
  modalOverlay: { flex: 1, backgroundColor: 'rgba(0,0,0,0.6)', justifyContent: 'center', alignItems: 'center' },
  modalContent: { width: '86%', maxWidth: 420, backgroundColor: '#111827', borderRadius: 12, padding: 16, alignItems: 'center' },
  modalImage: { width: '100%', height: 320, marginBottom: 12 },
  modalCloseButton: { backgroundColor: '#2563eb', paddingVertical: 10, paddingHorizontal: 20, borderRadius: 8 },
  modalCloseText: { color: 'white', fontWeight: '600' },
});
