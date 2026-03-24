# Sign2Text Mobile App

## Overview
A React Native (Expo) mobile application designed to interpret American Sign Language (ASL) via the camera and provide Speech-to-Text (STT) functionality. The app is currently under active development to be connected to the ASL-to-English translation model backend.

## Architecture & Navigation
The application uses `expo-router` for file-based routing. The main entry point is wrapped with context providers.
- **`app/_layout.tsx`**: The root layout that wraps the application in the `TranslationProvider` and defines a headless `Stack` navigator.
- **`app/index.tsx`**: The primary Camera and Transcription screen.
- **`app/saved.tsx`**: A screen dedicated to viewing, copying, exporting, and managing saved translations.
- **`app/settings.tsx`**: A screen displaying application information and settings.

## Core Components

### Screens
- **`CameraScreen` (`app/index.tsx`)**: 
  The monolithic main screen managing the camera feed (`expo-camera`), user permissions, dynamic UI overlays (like the focus frame and glowing animations), and toggling between ASL and STT modes. Currently, the ASL mode utilizes mock translation data on an interval for demonstration purposes.
- **`SavedScreen` (`app/saved.tsx`)**: 
  Displays a scrollable list of saved translations retrieved from context. Users can copy the text to clipboard, delete it, or export it to a local `.txt` file using `expo-file-system` and share it natively.

### UI Components (`app/components/`)
- **`BottomControls.tsx`**: 
  Houses the main recording actions depending on the app's state (`idle`, `recording`, `paused`). Shows main action buttons (Start, Stop, Pause/Resume) and secondary icons (QR Code Modal, Saved Translations button).
- **`TranslationBubble.tsx`**: 
  A floating overlay component displaying the active translation or transcript. It includes:
  - Mode toggles (ASL vs. STT).
  - Action icons (Copy, Save, Trash).
  - Font size slider to adjust the text dynamically.

## State Management

- **`TranslationContext.tsx`**: 
  A React Context (`TranslationProvider`) that provides global state for saved transcripts. It exposes `savedTranslations` array, along with `addTranslation` and `deleteTranslation` methods, accessible anywhere via the `useTranslations` hook.
- **`types.ts`**: Defines the central `Translation` interface (`id`, `text`, `date`).

## Custom Hooks

- **`useSpeechRecognition.ts` (`app/hooks/`)**: 
  A robust wrapper around the `expo-speech-recognition` module. It abstracts away permission requests, manages the start/stop lifecycle, processes incoming audio events, and handles the concatenation of generic `interim` and `final` speech results into a clean UI-ready string.

## Key Dependencies
- `expo-camera`
- `expo-router`
- `expo-speech-recognition`
- `expo-file-system`
- `lucide-react-native` (Icons)
- `@react-native-community/slider`
