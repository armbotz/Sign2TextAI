# Product Requirements Document (PRD): Sign2Text AI iPhone App

## 1. Vision & Goals
The **Sign2Text AI** mobile application aims to bridge the communication gap for the Deaf and Hard-of-Hearing (DHH) community by providing a portable, real-time American Sign Language (ASL) to English translation tool. By leveraging modern mobile cameras and powerful backend machine learning models, the app transforms visual sign language into accessible text and audio.

### High-Level Goals
- Provide seamless, real-time ASL-to-Text translation.
- Offer integrated Speech-to-Text (STT) for two-way communication.
- Ensure high performance and low latency via optimized streaming (WebRTC).
- Deliver a premium, user-friendly mobile experience using Expo and React Native.

---

## 2. Core Personas
- **ASL User (Deaf/HOH):** Uses the app to translate their signs into text for a hearing person to read.
- **Hearing Interlocutor:** Uses the STT feature to speak to the Deaf person, with results showing clearly on the screen.
- **Student/Learner:** Uses the app to practice ASL signs and receive real-time feedback.

---

## 3. Functional Requirements

### 3.1 Mode 1: ASL-to-Text (Visual Interpretation)
- **Real-time Video Feed:** Access the front or back camera with a focus frame for the user's upper body and hands.
- **Gesture Recognition:** Stream landmarks to a backend server (via WebRTC) for high-accuracy interpretation.
- **Dynamic Text Streaming:** Display recognized "gloss" (individual signs) and final English sentences nearly instantaneously using Server-Sent Events (SSE).
- **Visual Feedback:** Provide glowing edge animations to indicate detection or issues (e.g., "No person detected").
- **Camera Controls:** Toggle between front and back-facing cameras.

### 3.2 Mode 2: Speech-to-Text (Auditory Transcription)
- **High-Accuracy STT:** Utilize `expo-speech-recognition` to transcribe spoken English into text.
- **Toggle Interaction:** Easily switch between ASL mode and STT mode without losing context.
- **Interim Results:** Display live transcription as the user speaks, finalizing the sentence on pauses.

### 3.3 Translation Workspace
- **Dynamic Bubble:** A floating, translucent UI component that displays currently translated text.
- **Customization:** Allow users to adjust font size dynamically for better readability.
- **Actions:** Quick access to Copy, Save, and Clear the current transcription.

### 3.4 Translation History (Saved Translations)
- **Persistence:** Save translations locally on the device (using React Context and likely `AsyncStorage` or file system).
- **Management:** View a list of previous translations, copy them for external use, or delete them.
- **Exporting:** Allow users to export saved translations as `.txt` files for sharing.

### 3.5 Settings and Onboarding
- **App Info:** Version details and credits.
- **Permissions:** Robust handling of Camera and Microphone permissions with interactive requests.

---

## 4. Technical Requirements

- **Framework:** React Native with Expo (SDK 54+).
- **Routing:** `expo-router` for file-based navigation.
- **Communication Layer:**
  - **WebRTC:** For low-latency streaming of video/landmarks to the ML backend.
  - **SSE (Server-Sent Events):** For receiving translation updates from the server.
- **Icons & UI:** `lucide-react-native` for modern, premium icons.
- **State Management:** React Context (TranslationProvider) for lightweight global state.

---

## 5. Current Implementation Status (v1.0.0)
- ✅ Integrated Camera and Microphone permission handling.
- ✅ WebRTC initialization and SSE subscription logic implemented.
- ✅ STT via `expo-speech-recognition` is fully functional.
- ✅ Saved Translation history with "Export to File" feature.
- ✅ Modern, "Glassmorphism" styled UI with Lucide icons.
- 🚧 Dynamic translation from real backend is being finalized (currently supports mock/experimental SSE streams).

---

## 6. Future Roadmap
1. **Full Backend Integration:** Transition from mock gloss streams to production ML model results.
2. **Offline Mode:** Explore on-device landmark extraction to reduce server load.
3. **Multi-language Support:** Translate from ASL into multiple spoken languages.
4. **Haptic Feedback:** Use `expo-haptics` to confirm successful sign detection.
