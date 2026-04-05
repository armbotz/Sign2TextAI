# Sign2Text Mobile App Technical Documentation

## Overview
A React Native (Expo) mobile application designed to interpret American Sign Language (ASL) via real-time video and provide Speech-to-Text (STT) functionality. The app interfaces with a Python FastAPI backend for high-performance sign recognition and LLM-based translation.

## Architecture & Navigation
The application uses `expo-router` for file-based routing.
- **`app/_layout.tsx`**: The root layout that wraps the application in the `TranslationProvider` and defines the core navigation structure.
- **`app/index.tsx`**: The primary interaction screen, managing the camera feed, real-time data ingestion, and mode switching.
- **`app/saved.tsx`**: A dedicated screen for viewing and exporting session history.
- **`app/settings.tsx`**: Configuration screen for setting the backend API/SSE URL.

## Core Services & Integration

### WebRTC & SSE (`app/services/webrtc.ts`)
The app uses a custom service layer to manage the real-time communication stack:
- **`initWebRTC`**: Initializes the device camera and handles the WebRTC signaling to stream video frames (or MJPEG frames) to the backend.
- **`EventSource` (SSE)**: Connects to the backend's `/stream` endpoint to receive asynchronous events:
  - `gloss_updated`: Real-time ASL gloss predictions.
  - `sentence_boundary`: Trigger for the end of a signed sentence.
  - `translation`: Final English translation from the LLM.

### Custom Hooks
- **`useSpeechRecognition.ts`**: Provides a managed lifecycle for the `expo-speech-recognition` module, handling permissions, acoustic events, and transcript concatenation.
- **`useTranslations.ts`**: A hook for interacting with the `TranslationContext` to persist session data locally.

## UI Components (`app/components/`)
- **`BottomControls.tsx`**: Manages the recording lifecycle states (`idle`, `recording`, `paused`).
- **`TranslationBubble.tsx`**: A complex overlay that displays:
  - Real-time ASL glosses (pending).
  - Final translated sentences.
  - STT transcripts.
  - Dynamic font size adjustments.
  - Quick actions (Save, Copy, Clear).

## State Management
- **`TranslationContext.tsx`**: A React Context provider that persists saved translation session data across the app using `AsyncStorage`.

## Key Dependencies
- `react-native-webrtc`: Core video integration.
- `react-native-sse`: Real-time data streaming.
- `expo-router`: File-system routing.
- `expo-speech-recognition`: Native speech-to-text.
- `lucide-react-native`: Modern iconography.
- `@react-native-community/slider`: Interactive font resizing.
