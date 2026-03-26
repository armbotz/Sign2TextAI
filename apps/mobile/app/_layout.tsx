import { Stack } from 'expo-router';
import { StatusBar } from 'react-native';
import { TranslationProvider } from '../context/TranslationContext';

export default function Layout() {
  return (
    <TranslationProvider>
      <StatusBar barStyle="light-content" />
      {/* screenOptions={{ headerShown: false }} hides the default 
        iOS/Android top bar because we have our own custom UI.
      */}
      <Stack screenOptions={{ headerShown: false }}>
        <Stack.Screen name="index" />
        <Stack.Screen name="saved" />
      </Stack>
    </TranslationProvider>
  );
}