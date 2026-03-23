import React from 'react';
import { Text, TouchableOpacity, View, StyleSheet } from 'react-native';
import Slider from '@react-native-community/slider';
import { Copy, Save, Trash2 } from 'lucide-react-native';

type RecordingStatus = 'idle' | 'recording' | 'paused';

export default function TranslationBubble({
  translation,
  pendingAsl = "",
  isTranslatingAsl = false,
  status,
  onCopy,
  onSave,
  onClear,
  bottomOffset,
  mode,
  onModeChange,
  sttTranscript,
  recognizing,
  fontSize,
  onFontSizeChange,
}: {
  translation: string;
  pendingAsl?: string;
  isTranslatingAsl?: boolean;
  status: RecordingStatus;
  onCopy: () => void;
  onSave: () => void;
  onClear: () => void;
  bottomOffset?: number;
  mode: 'asl' | 'stt';
  onModeChange: (m: 'asl' | 'stt') => void;
  sttTranscript: string;
  recognizing: boolean;
  fontSize: number;
  onFontSizeChange: (n: number) => void;
}) {
  const displayed = mode === 'asl' ? translation : sttTranscript;
  if (!displayed && mode === 'asl' && status === 'idle') return null;

  return (
    <View style={[styles.translationBubble, bottomOffset ? { bottom: bottomOffset } : null]}>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <View style={{ flexDirection: 'row', backgroundColor: 'rgba(255,255,255,0.04)', padding: 4, borderRadius: 8 }}>
          <TouchableOpacity onPress={() => onModeChange('asl')} style={{ paddingVertical: 6, paddingHorizontal: 12, backgroundColor: mode === 'asl' ? 'rgba(255,255,255,0.06)' : 'transparent', borderRadius: 8 }}>
            <Text style={{ color: mode === 'asl' ? 'white' : '#9ca3af', fontWeight: '600' }}>ASL</Text>
          </TouchableOpacity>
          <TouchableOpacity onPress={() => onModeChange('stt')} style={{ paddingVertical: 6, paddingHorizontal: 12, backgroundColor: mode === 'stt' ? 'rgba(255,255,255,0.06)' : 'transparent', borderRadius: 8, marginLeft: 8 }}>
            <Text style={{ color: mode === 'stt' ? 'white' : '#9ca3af', fontWeight: '600' }}>STT</Text>
          </TouchableOpacity>
        </View>
        <View style={styles.bubbleActions}>
           <TouchableOpacity onPress={onCopy} style={styles.actionIcon}><Copy size={16} color="#ccc" /></TouchableOpacity>
           <TouchableOpacity onPress={onSave} style={styles.actionIcon}><Save size={16} color="#ccc" /></TouchableOpacity>
           <TouchableOpacity onPress={onClear} style={styles.actionIcon}><Trash2 size={16} color="#ccc" /></TouchableOpacity>
        </View>
      </View>
      <Text style={[styles.translationText, { fontSize, lineHeight: Math.round(fontSize * 1.4) }]}>
        {mode === 'stt' ? (
          sttTranscript || <Text style={styles.placeholderText}>{recognizing ? 'Listening...' : 'No speech detected'}</Text>
        ) : (
          <Text>
            {translation ? <Text>{translation}{' '}</Text> : null}
            {isTranslatingAsl ? (
              <Text style={styles.translatingText}>[Translating...]</Text>
            ) : pendingAsl ? (
              <Text style={styles.pendingText}>{pendingAsl}</Text>
            ) : null}
            {(!translation && !pendingAsl && !isTranslatingAsl) && (
              <Text style={styles.placeholderText}>Waiting for ASL...</Text>
            )}
            {status === 'recording' && <View style={styles.cursor} />}
          </Text>
        )}
      </Text>

      <View style={styles.sliderContainer}>
        <Slider
          style={{ flex: 1, height: 40 }}
          minimumValue={8}
          maximumValue={32}
          step={2}
          value={fontSize}
          minimumTrackTintColor="#2563eb"
          maximumTrackTintColor="#777"
          thumbTintColor="#fff"
          onValueChange={onFontSizeChange}
        />
        <Text style={styles.sliderValue}>{fontSize}pt</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  translationBubble: { position: 'absolute', bottom: 160, left: 16, right: 16, backgroundColor: 'rgba(28, 28, 44, 0.7)', borderRadius: 16, padding: 16, borderWidth: 1, borderColor: 'rgba(255,255,255,0.1)', zIndex: 1100 },
  bubbleActions: { flexDirection: 'row', gap: 12 },
  actionIcon: { padding: 4 },
  translationText: { color: 'white', fontSize: 18, fontWeight: '500', lineHeight: 24 },
  placeholderText: { color: 'rgba(255,255,255,0.3)', fontStyle: 'italic' },
  pendingText: { color: 'rgba(255,255,255,0.5)' },
  translatingText: { color: '#fbbf24', fontStyle: 'italic' },
  cursor: { width: 8, height: 20, backgroundColor: '#ffffffff', marginBottom: -4 },
  sliderContainer: { marginTop: 12, flexDirection: 'row', alignItems: 'center' },
  sliderValue: { color: '#9ca3af', marginLeft: 12, width: 56, textAlign: 'right', fontWeight: '600' },
});
