# Sign2TextAI Mobile App 👋

The Sign2TextAI Mobile App is a full-featured, cross-platform mobile application built with [Expo](https://expo.dev) and React Native. It provides real-time American Sign Language (ASL) and Speech-to-Text (STT) translation directly on your smartphone.

## 🚀 Key Features

- **Mobile Sign Language Interpretation:** Uses the device's camera to capture gestures and translates them into text via the Sign2TextAI backend.
- **WebRTC & SSE:** Robust real-time communication using `react-native-webrtc` for video and `react-native-sse` for data streams.
- **Dual-Mode Translation:** Seamlessly toggle between ASL and Speech mode.
- **Native STT Integration:** Uses `expo-speech-recognition` for high-quality speech-to-text.
- **Floating Translation Bubbles:** Real-time feedback with adjustable font sizes and easy copy-to-clipboard actions.
- **Session History:** Locally stores and manages saved translations for later reference.
- **Native Sharing:** Export and share translations directly from the app.

## 🏗️ Architecture & Navigation

The application uses `expo-router` for file-based routing:

- **`app/index.tsx`:** The primary Camera and Transcription screen.
- **`app/saved.tsx`:** View, manage, and export saved translations.
- **`app/settings.tsx`:** Configure the backend URL and app preferences.
- **`app/TranslationContext.tsx`:** Global state provider for saved sessions.

## 🚦 Getting Started

### Prerequisites

- **Sign2TextAI Backend:** The backend server (`api_server.py`) must be running and accessible over a public URL (e.g., ngrok) or local network.
- **Node.js:** Ensure you have Node.js installed.
- **Expo Go (Optional):** For quick testing on physical devices.

### Installation

1.  **Clone and Install Dependencies:**
    ```bash
    git clone https://github.com/Parad0xF/Sign2TextAI.git
    cd Sign2TextAI/apps/mobile
    npm install
    ```

2.  **Configuration:**
    - Open the app and navigate to the **Settings** screen.
    - Enter your backend URL (e.g., `https://xyz.ngrok-free.app` or `http://192.168.1.x:8000`).

### Running the App

1.  **Start the Expo Development Server:**
    ```bash
    npx expo start
    ```

2.  **Run on Device/Emulator:**
    - **Android:** `npx expo run:android`
    - **iOS:** `npx expo run:ios` (Requires macOS and Xcode)
    - **Expo Go:** Scan the QR code in the terminal with the Expo Go app.

## 🛠️ Build & Deployment

For a production build, use [EAS Build](https://docs.expo.dev/build/introduction/):
```bash
eas build --platform [android|ios]
```

## 📄 License & Contact

- **Author:** LaPlace Sallis IV ([laplace.sallis@gmail.com](mailto:laplace.sallis@gmail.com))
- **GitHub:** [laplaces42](https://github.com/laplaces42)
