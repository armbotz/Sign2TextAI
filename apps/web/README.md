# Sign2TextAI Web Interface

The Sign2TextAI Web Interface is a lightweight, high-performance vanilla JavaScript application that provides real-time American Sign Language (ASL) and Speech-to-Text (STT) translation.

## 🚀 Key Features

- **Dual-Mode Translation:** Switch between ASL sign recognition and speech-to-text.
- **ASL Recognition:** Integrated with the Sign2TextAI backend via Server-Sent Events (SSE) for low-latency gloss updates and translations.
- **Speech-to-Text (STT):** Continuous speech recognition using the Google Cloud Speech-to-Text API.
- **Live Captions:** Real-time feedback with adjustable font sizes.
- **Text-to-Speech (TTS):** Optionally speaks out translated text using the backend TTS engine.
- **Session History:** Locally stores translation blocks for easy review, copying, and saving.
- **Mobile-Responsive:** Adaptive UI using modern CSS for desktop and mobile browsers.

## 🏗️ Architecture

The app is built using clean, modular vanilla JavaScript:

- **`app.js`:** Main application controller managing UI state, backend communication, and event routing.
- **`camera.js`:** Manages webcam access and MediaStream lifecycle.
- **`captions.js`:** Specialized renderer for the live captioning interface.
- **`googleSttSource.js`:** Handles real-time speech-to-text via WebSocket connection to the backend.
- **`index.html` & `style.css`:** Core structure and design using modern CSS flexbox/grid and glassmorphism.

## 🛠️ Getting Started

### Prerequisites

- **Sign2TextAI Backend:** The backend server (`api_server.py`) must be running and accessible.
- **Google Cloud STT Key:** For speech-to-text functionality, a service account JSON is required by the backend.

### Setup & Run

1.  **Configure Backend Proxy (Optional):**
    If running locally, ensure the `BACKEND_HTTP_BASE` in `app.js` points to your backend instance:
    ```javascript
    let BACKEND_HTTP_BASE = 'http://127.0.0.1:8000';
    ```

2.  **Serve the Application:**
    Since the app uses ES Modules, it must be served through a web server (not opened from `file:///`):
    ```bash
    # Example using Python:
    python -m http.server 8080
    
    # Or using live-server:
    npx live-server .
    ```

3.  **Access the App:**
    Open `http://localhost:8080` in your browser.

## 🚦 Usage Tips

- **Connecting to Ngrok:** If your backend is hosted remotely via ngrok, the app will prompt for the URL on first launch if it cannot detect a local instance.
- **Google STT Setup:** Ensure your Google Cloud service account JSON is configured on the backend to avoid errors in Speech mode.
- **Clear & Save:** Use the "Clear" button to wipe the current canvas, and "Save" to move the current transcript into the local history sidebar.

## 📄 License & Contact

- **Author:** LaPlace Sallis IV ([laplace.sallis@gmail.com](mailto:laplace.sallis@gmail.com))
- **GitHub:** [laplaces42](https://github.com/laplaces42)
