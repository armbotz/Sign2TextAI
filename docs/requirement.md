# Sign2TextAI: Technical Requirements

This document outlines the technical requirements for the Sign2TextAI application suite, comprising the backend inference server, the web client, and the mobile application.

## 1. Functional Requirements

### 1.1 Backend Inference Server (`apps/backend`)
- **R1.1.1: Real-time Feature Extraction.** The system must extract anatomical landmarks (21 points per hand, 33 body points) from video frames using MediaPipe/RTMW.
- **R1.1.2: Sign Classification.** The system must classify sequences of landmarks into ASL glosses using a custom-trained model (supported by `webcam_pro_final.py`).
- **R1.1.3: Sign Spotting.** The system must automatically detect the start and end of a sign based on motion and hand presence thresholds.
- **R1.1.4: ASL-to-English Translation.** The system must translate sequences of ASL glosses into grammatically correct English sentences using an LLM (Ollama/Gemini).
- **R1.1.5: Video Streaming.** The system must provide a low-latency MJPEG video stream with landmark overlays for visual feedback.
- **R1.1.6: Real-time Data Bus.** The system must broadcast classification results, translations, and system status via Server-Sent Events (SSE).
- **R1.1.7: API Control Surface.** The system must provide REST endpoints to start/stop the pipeline, reset state, and adjust confidence thresholds.

### 1.2 Web Client (`apps/web`)
- **R1.2.1: Dual-Mode Operation.** The client must support switching between ASL Translation mode (camera-based) and Speech-to-Text mode (microphone-based).
- **R1.2.2: Live Captions.** The client must display real-time captions for both sign translation and speech recognition.
- **R1.2.3: Text-to-Speech (TTS).** The client must optionally speak out the translated text using a backend TTS API or local synthesis.
- **R1.2.4: Session History.** The client must maintain a local history of translated segments with the ability to copy, save, or clear them.
- **R1.2.5: Backend Integration.** The client must consume the backend's SSE stream and control the inference pipeline via REST.

### 1.3 Mobile Client (`apps/mobile`)
- **R1.3.1: Mobile Video Integration.** The client must use `react-native-webrtc` or similar to handle local camera feeds and interface with the backend.
- **R1.3.2: SSE Data Handling.** The client must process real-time SSE events for gloss updates and sentence boundaries.
- **R1.3.3: Speech Recognition.** The client must use native speech recognition (`expo-speech-recognition`) for the STT mode.
- **R1.3.4: Native Utilities.** The client must support native sharing, clipboard management, and persistent local storage for translations.

## 2. Non-Functional Requirements

### 2.1 Performance & Latency
- **N1.1: End-to-End Latency.** The processing delay from sign completion to translation display should be less than 500ms (excluding LLM inference time).
- **N1.2: Inference Frame Rate.** The backend should process video at a minimum of 15-20 FPS on compatible hardware (NVIDIA GPU recommended).
- **N1.3: Startup Time.** The inference server should support model caching to allow near-instant restarts after the initial model load.

### 2.2 Scalability & Architecture
- **N2.1: Decoupled Logic.** The UI (Web/Mobile) must be decoupled from the inference logic, communicating only via standardized API/SSE protocols.
- **N2.2: Extensible Translation.** The translation layer should support multiple backends (Ollama, Gemini, DeepSeek) through a unified interface.

### 2.3 Connectivity & Environment
- **N3.1: Remote Access.** The backend must support tunneling (e.g., ngrok) to allow mobile and web clients to connect over the internet.
- **N3.2: Hardware Independence.** While optimized for NVIDIA GPUs, the backend should provide fallback mechanisms for CPU-based inference where possible.

## 3. External Dependencies
- **Inference Engine:** MediaPipe, RTMW, PyTorch.
- **Translation:** Ollama (local), Google Generative AI (cloud).
- **Speech-to-Text:** Google Speech-to-Text API (Web), Native Speech API (Mobile).
- **Communication:** FastAPI (REST), SSE (Data Stream), MJPEG (Video).
