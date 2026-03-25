import { useRouter } from 'expo-router';
import { ChevronLeft, Info, Server, Settings as SettingsIcon } from 'lucide-react-native';
import React, { useState, useEffect } from 'react';
import { StyleSheet, Text, TouchableOpacity, View, ScrollView, TextInput } from 'react-native';
import { getBackendUrl, setBackendUrl, DEFAULT_BACKEND_URL, ensureBackendUrlLoaded } from './services/webrtc';

export default function SettingsScreen() {
  const router = useRouter();
  const [url, setUrl] = useState(getBackendUrl());

  useEffect(() => {
    // Sync on mount in case it was loaded in background
    ensureBackendUrlLoaded().then(setUrl);
  }, []);

  const handleUrlChange = (newUrl: string) => {
    setUrl(newUrl);
    setBackendUrl(newUrl);
  };

  const handleReset = () => {
    const defaultUrl = DEFAULT_BACKEND_URL;
    setUrl(defaultUrl);
    setBackendUrl(defaultUrl);
  };

  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <TouchableOpacity onPress={() => router.back()} style={styles.backButton}>
          <ChevronLeft color="#e6f5ff" size={28} />
        </TouchableOpacity>
        <Text style={styles.headerTitle}>Settings</Text>
        <View style={{ width: 28 }} />
      </View>

      <ScrollView style={styles.listContainer} contentContainerStyle={{ paddingBottom: 40 }}>
        <View style={styles.section}>
          <Text style={styles.sectionTitle}>Backend Configuration</Text>
          <View style={styles.card}>
            <View style={styles.settingRow}>
              <View style={styles.settingIconContainer}>
                <Server size={20} color="#cfefff" />
              </View>
              <View style={styles.settingTextContainer}>
                <Text style={styles.settingTitle}>API URL</Text>
                <TextInput
                  style={styles.textInput}
                  value={url}
                  onChangeText={handleUrlChange}
                  placeholder="http://192.168.1.20:8000"
                  placeholderTextColor="#4b5563"
                  autoCapitalize="none"
                  autoCorrect={false}
                />
                <TouchableOpacity onPress={handleReset} style={styles.resetButton}>
                  <Text style={styles.resetButtonText}>Reset to Default</Text>
                </TouchableOpacity>
                <Text style={styles.settingDescription}>For remote demos, enter your ngrok URL here.</Text>
              </View>
            </View>
          </View>
        </View>

        <View style={styles.section}>
          <Text style={styles.sectionTitle}>About</Text>
          <View style={styles.card}>
            <View style={styles.settingRow}>
              <View style={styles.settingIconContainer}>
                <Info size={20} color="#cfefff" />
              </View>
              <View style={styles.settingTextContainer}>
                <Text style={styles.settingTitle}>App Version</Text>
                <Text style={styles.settingDescription}>1.0.0</Text>
              </View>
            </View>
          </View>
        </View>
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#17151fff' },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 16, paddingTop: 60, paddingBottom: 16, backgroundColor: '#17151fff', borderBottomWidth: 1, borderBottomColor: '#141825ff' },
  backButton: { padding: 8, marginLeft: -8 },
  headerTitle: { fontSize: 18, fontWeight: 'bold', color: '#e6f5ff' },
  listContainer: { flex: 1, padding: 16 },
  section: { marginBottom: 24 },
  sectionTitle: { fontSize: 14, fontWeight: '600', color: '#9fb6c8', marginBottom: 8, marginLeft: 4, textTransform: 'uppercase', letterSpacing: 0.5 },
  card: { backgroundColor: '#222234ff', borderRadius: 16, padding: 16, shadowColor: '#000', shadowOffset: { width: 0, height: 1 }, shadowOpacity: 0.08, shadowRadius: 6, elevation: 3, borderWidth: 1, borderColor: '#08304a' },
  settingRow: { flexDirection: 'row', alignItems: 'center' },
  settingIconContainer: { width: 40, height: 40, borderRadius: 20, backgroundColor: 'rgba(10,126,164,0.12)', alignItems: 'center', justifyContent: 'center', marginRight: 12 },
  settingTextContainer: { flex: 1 },
  settingTitle: { fontSize: 16, color: '#e6f5ff', fontWeight: '500', marginBottom: 2 },
  settingDescription: { fontSize: 12, color: '#9bb7c7', marginTop: 4 },
  textInput: {
    backgroundColor: 'rgba(0,0,0,0.2)',
    borderRadius: 8,
    padding: 10,
    color: 'white',
    fontSize: 14,
    borderWidth: 1,
    borderColor: '#374151',
    marginTop: 4,
  },
  resetButton: {
    backgroundColor: '#374151',
    borderRadius: 8,
    padding: 8,
    marginTop: 8,
    alignSelf: 'flex-start',
  },
  resetButtonText: {
    color: '#9fb6c8',
    fontSize: 12,
    fontWeight: '600',
  },
});
