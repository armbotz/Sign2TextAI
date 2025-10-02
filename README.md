# Sign2TextAI

Sign2TextAI is a minimal, real-time application that converts American Sign Language (ASL) hand gestures detected from a webcam into text. It uses computer vision and machine learning to recognize hand landmarks and classify simple hand poses.

## Features

- **Live ASL-to-Text Loop:** Uses your webcam to detect hand gestures and displays the recognized text on screen.
- **Hand Landmark Detection:** Employs MediaPipe for robust hand tracking.
- **Extensible Classification:** Supports loading a trained classifier (e.g. with joblib) for custom gesture recognition.
- **Heuristic Demo:** Includes a simple fallback for basic gestures like "FIST", "OPEN", and "PINCH" for demo purposes.
- **Configurable:** Choose camera, confidence thresholds, and model/labels via command line options.

## Installation

```bash
pip install opencv-python mediapipe numpy joblib
```

## Usage

Run the main script with options:

```bash
python main.py --model asl_model.pkl --labels labels.txt --camera 0
```

- `--model`: Path to a trained classifier (optional; e.g. created with scikit-learn/joblib).
- `--labels`: Path to a labels.txt file (optional; one label per line).
- `--camera`: Webcam index (default is 0).
- `--min-detect`: Minimum detection confidence for MediaPipe (default is 0.6).
- `--min-track`: Minimum tracking confidence for MediaPipe (default is 0.5).

## How it Works

1. **Webcam Input:** Captures live video from your webcam.
2. **Hand Tracking:** MediaPipe detects and tracks hand landmarks.
3. **Feature Extraction:** Landmark coordinates are normalized for classification.
4. **Gesture Recognition:**
    - If a model is provided: Predicts gesture using the model and optional labels.
    - Otherwise: Uses a heuristic to classify basic gestures ("FIST", "OPEN", "PINCH").
5. **Display:** The recognized gesture is shown as text overlay on the video feed.

## Example Gestures

- **FIST:** When fingertips are close to the palm.
- **OPEN:** When fingertips are spread out from the palm.
- **PINCH:** When thumb and index finger are very close together.

## Dependencies

- [OpenCV](https://opencv.org/) (`opencv-python`)
- [MediaPipe](https://mediapipe.dev/)
- [NumPy](https://numpy.org/)
- [joblib](https://joblib.readthedocs.io/) (optional, for loading trained models)

## Extending

You can train your own gesture classifier and use it with this application. See `main.py` for details on loading models and mapping labels.

## License

MIT

## Acknowledgments

- Built with [MediaPipe Hands](https://google.github.io/mediapipe/solutions/hands.html)
- Inspired by open-source ASL recognition research