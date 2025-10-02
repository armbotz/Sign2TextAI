# sign2textai.py
# Minimal Sign2TextAI: webcam → hand landmarks → label → on-screen text
# Dependencies: opencv-python, mediapipe, numpy. Optional: joblib (if using a model).
# pip install opencv-python mediapipe numpy joblib

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    print("Missing dependency: mediapipe. Install with: pip install mediapipe", file=sys.stderr)
    sys.exit(1)

# Optional model loader
def load_model(model_path):
    if not model_path:
        return None
    try:
        import joblib  # lazy import
        return joblib.load(model_path)
    except Exception as e:
        print(f"[WARN] Could not load model at {model_path}: {e}")
        return None

def normalize_landmarks(landmarks):
    """
    landmarks: list of (x,y,z) in image coords normalized [0,1] by MediaPipe
    Returns a flat, translation-scale normalized vector for classification.
    """
    pts = np.array(landmarks, dtype=np.float32)[:, :2]  # use x,y only for baseline
    # Translate to wrist (landmark 0) origin
    origin = pts[0].copy()
    pts -= origin
    # Scale normalize by max absolute coordinate to keep roughly [-1,1]
    scale = np.max(np.abs(pts)) + 1e-6
    pts /= scale
    return pts.flatten()

def heuristic_label(landmarks):
    """
    Extremely simple fallback to prove the loop:
    - "FIST" if average fingertip spread is small
    - "OPEN" if spread is large
    - "PINCH" if thumb-index distance is very small
    """
    tip_ids = [4, 8, 12, 16, 20]  # thumb & fingertips
    pts = np.array(landmarks, dtype=np.float32)[:, :2]
    thumb_tip = pts[4]
    index_tip = pts[8]
    palm = pts[0]

    # distances
    spread = np.mean(np.linalg.norm(pts[tip_ids] - palm, axis=1))
    pinch = np.linalg.norm(thumb_tip - index_tip)

    # Heuristic thresholds (empirical; adjust if needed)
    if pinch < 0.03:
        return "PINCH"
    if spread < 0.08:
        return "FIST"
    return "OPEN"

def draw_label(frame, text, conf=None):
    label = f"{text}" if conf is None else f"{text} ({conf:.2f})"
    cv2.rectangle(frame, (10, 10), (10 + 280, 50), (0, 0, 0), -1)
    cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser(description="Sign2TextAI - minimal ASL-to-text loop")
    ap.add_argument("--model", type=str, default=None, help="Path to trained classifier (e.g., asl_model.pkl)")
    ap.add_argument("--labels", type=str, default=None, help="Path to labels.txt (one label per line) for the model")
    ap.add_argument("--camera", type=int, default=0, help="Webcam index")
    ap.add_argument("--min-detect", type=float, default=0.6, help="Min detection confidence for MediaPipe")
    ap.add_argument("--min-track", type=float, default=0.5, help="Min tracking confidence for MediaPipe")
    args = ap.parse_args()

    model = load_model(args.model)
    label_map = None
    if args.labels and Path(args.labels).exists():
        with open(args.labels, "r", encoding="utf-8") as f:
            label_map = [line.strip() for line in f if line.strip()]

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=args.min_detect,
        min_tracking_confidence=args.min_track,
    )
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}", file=sys.stderr)
        sys.exit(1)

    fps_time = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(frame_rgb)

            prediction_text = "No hand"
            conf = None

            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]
                # Draw landmarks for UX
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                # Prepare features
                landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
                feat = normalize_landmarks(landmarks).reshape(1, -1)

                if model is not None:
                    try:
                        # Support both predict and predict_proba
                        y_pred = model.predict(feat)[0]
                        if hasattr(model, "predict_proba"):
                            proba = model.predict_proba(feat)[0]
                            # if labels exist, map index to string; else assume model returns string
                            if label_map is not None and isinstance(y_pred, (int, np.integer)):
                                prediction_text = label_map[int(y_pred)]
                                conf = float(np.max(proba))
                            else:
                                prediction_text = str(y_pred)
                                conf = float(np.max(proba))
                        else:
                            prediction_text = label_map[int(y_pred)] if (label_map is not None and isinstance(y_pred, (int, np.integer))) else str(y_pred)
                    except Exception as e:
                        prediction_text = f"Model error"
                        conf = None
                else:
                    # Heuristic fallback (not true ASL, just a live demo)
                    prediction_text = heuristic_label(landmarks)

            # FPS overlay
            now = time.time()
            fps = 1.0 / max(1e-6, (now - fps_time))
            fps_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            draw_label(frame, prediction_text, conf)
            cv2.imshow("Sign2TextAI", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):  # ESC or q to quit
                break
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
