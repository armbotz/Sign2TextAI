# Sign2TextAI Backend: Inference & API Server

The Sign2TextAI Backend is a high-performance FastAPI server that handles real-time American Sign Language (ASL) gesture recognition, sign-to-gloss classification, and gloss-to-English translation.

## 🚀 Key Features

- **Real-Time Inference Pipeline:** Uses `webcam_pro_final.py` to manage a low-latency pipeline including human tracking, landmark extraction (MediaPipe/RTMW), and sign classification.
- **FastAPI Wrapper:** Provides a robust REST and SSE (Server-Sent Events) interface for web and mobile clients.
- **Model Caching:** Optimized startup with GPU model caching, allowing the inference loop to stop and start instantly without reloading heavy models.
- **Ollama Integration:** Uses local LLMs (via Ollama) to translate raw ASL glosses into natural English sentences.
- **WebRTC & MJPEG Support:** Provides a live MJPEG video feed with visual overlays and supports WebRTC frame buffering.
- **Multi-Client Sync:** Synchronizes state across multiple connected clients via a thread-safe SSE event bus.

## 🛠️ Architecture

The backend is built around the `InferencePipeline` class, which runs in a dedicated background thread to ensure consistent frame processing:

1.  **Camera/Video Stream:** Captures frames from local webcam or WebRTC buffer.
2.  **Person Tracker:** Isolates the signer to reduce background noise.
3.  **Feature Extractor:** Extracts anatomical landmarks using MediaPipe or RTMW.
4.  **Sign Spotter:** Detects the boundaries of individual signs.
5.  **Classification:** Uses a trained PyTorch model to classify glosses.
6.  **Translation:** Batches glosses into sentences and translates them using Ollama or Gemini.

## 🚦 Getting Started

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA (recommended for performance)
- **Ollama:** For local translation support.

### Installation

1.  **Clone and Setup Environment:**
    ```bash
    git clone https://github.com/Parad0xF/Sign2TextAI.git
    cd Sign2TextAI/apps/backend
    python -m venv .venv
    source .venv/bin/activate  # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    ```

2.  **Ollama Setup:**
    - Download and install [Ollama](https://ollama.com/).
    - Pull the required model:
      ```bash
      ollama pull qwen2.5:3b  # Or your preferred model
      ```
    - Ensure Ollama is running (`ollama serve`).

3.  **Environment Variables:**
    Create a `.env` file in the `apps/backend` directory:
    ```env
    GOOGLE_API_KEY=your_gemini_api_key_here  # Optional: for Gemini translation
    OLLAMA_URL=http://localhost:11434
    ```

### Running the Server

Start the API server:
```bash
python api_server.py --port 8000 --host 0.0.0.0
```
- Use `--auto_start` to begin inference immediately on startup.
- Access the API documentation at `http://localhost:8000/docs`.

## 🔌 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/video_feed` | Live MJPEG stream with overlays. |
| `GET` | `/stream` | SSE endpoint for real-time glosses and translations. |
| `POST` | `/start` | Launch the inference pipeline. |
| `POST` | `/stop` | Stop the pipeline (keeps models cached). |
| `POST` | `/reset` | Reset trackers and clear translation history. |
| `POST` | `/threshold` | Adjust classification confidence threshold. |

## ⚠️ Legacy Note

Files like `letter_interpreter.py` and `word_interpreter.py` are part of the initial prototype and are currently kept for reference. The production-ready entry point is `api_server.py`.

## 📄 License & Contact

- **Author:** LaPlace Sallis IV ([laplace.sallis@gmail.com](mailto:laplace.sallis@gmail.com))
- **GitHub:** [laplaces42](https://github.com/laplaces42)
