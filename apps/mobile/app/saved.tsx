import { useRouter } from 'expo-router';
import {
  ChevronLeft,
  Copy,
  Save,
  Trash2
} from 'lucide-react-native';
import React from 'react';
import {
  Clipboard,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View
} from 'react-native';
import { useTranslations } from './TranslationContext';

export default function SavedScreen() {
  const router = useRouter();
  const { savedTranslations, deleteTranslation } = useTranslations();

  return (
    <View style={styles.savedContainer}>
      <View style={styles.header}>
        {/* Router Back Action */}
        <TouchableOpacity onPress={() => router.back()} style={styles.backButton}>
          <ChevronLeft color="#e6f5ff" size={28} />
        </TouchableOpacity>
        <Text style={styles.headerTitle}>Saved Translations</Text>
        <View style={{ width: 28 }} />
      </View>

      <ScrollView style={styles.listContainer} contentContainerStyle={{ paddingBottom: 40 }}>
        {savedTranslations.length === 0 ? (
          <View style={styles.emptyState}>
            <View style={styles.emptyIconCircle}>
              <Save color="#cdeeff" size={40} />
            </View>
            <Text style={styles.emptyText}>No saved translations yet.</Text>
          </View>
        ) : (
          savedTranslations.map((item) => (
            <View key={item.id} style={styles.card}>
              <View style={styles.cardHeader}>
                 <Text style={styles.dateText}>{item.date}</Text>
              </View>
              <Text style={styles.cardText}>{item.text}</Text>
              <View style={styles.cardActions}>
                  <TouchableOpacity onPress={() => Clipboard.setString(item.text)} style={styles.cardBtn}>
                    <Copy size={14} color="#cfefff" />
                    <Text style={styles.cardBtnText}>Copy</Text>
                 </TouchableOpacity>
                  <TouchableOpacity onPress={() => deleteTranslation(item.id)} style={[styles.cardBtn, styles.deleteBtn]}>
                    <Trash2 size={14} color="#ff9494" />
                    <Text style={[styles.cardBtnText, styles.deleteText]}>Delete</Text>
                 </TouchableOpacity>
              </View>
            </View>
          ))
        )}
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  savedContainer: { flex: 1, backgroundColor: '#131828' },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 16, paddingTop: 60, paddingBottom: 16, backgroundColor: '##0c1020', borderBottomWidth: 1, borderBottomColor: '#141825ff' },
  backButton: { padding: 8, marginLeft: -8 },
  headerTitle: { fontSize: 18, fontWeight: 'bold', color: '#e6f5ff' },
  listContainer: { flex: 1, padding: 16 },
  emptyState: { flex: 1, alignItems: 'center', justifyContent: 'center', marginTop: 100 },
  emptyIconCircle: { width: 80, height: 80, borderRadius: 40, backgroundColor: '#0e2630ff', alignItems: 'center', justifyContent: 'center', marginBottom: 16 },
  emptyText: { color: '#9fb6c8', fontSize: 14, fontWeight: '500' },
  card: { backgroundColor: '#1a283bff', borderRadius: 16, padding: 16, marginBottom: 16, shadowColor: '#000', shadowOffset: { width: 0, height: 1 }, shadowOpacity: 0.08, shadowRadius: 6, elevation: 3, borderWidth: 1, borderColor: '#08304a' },
  cardHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 },
  langBadge: { backgroundColor: 'rgba(10,126,164,0.12)', paddingHorizontal: 8, paddingVertical: 4, borderRadius: 6 },
  langText: { color: '#bfefff', fontSize: 10, fontWeight: '700' },
  dateText: { color: '#9bb7c7', fontSize: 10 },
  cardText: { fontSize: 16, color: '#e6f5ff', lineHeight: 24, fontWeight: '500', marginBottom: 16 },
  cardActions: { flexDirection: 'row', justifyContent: 'flex-end', borderTopWidth: 1, borderTopColor: 'rgba(255,255,255,0.03)', paddingTop: 12, gap: 8 },
  cardBtn: { flexDirection: 'row', alignItems: 'center', paddingHorizontal: 12, paddingVertical: 6, borderRadius: 8, backgroundColor: 'rgba(255,255,255,0.03)', gap: 6 },
  cardBtnText: { fontSize: 12, fontWeight: '500', color: '#cfefff' },
  deleteBtn: { backgroundColor: 'rgba(255, 85, 85, 0.08)' },
  deleteText: { color: '#ff9494' },
});