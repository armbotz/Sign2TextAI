### Simple test to test IF camera is connected and accessible by other applications.
# arman- maybe i ammissing a step running the backiend for koko's model trainer?

import cv2
import numpy as np
import time

try:
    from rtmlib import Wholebody
    HAS_RTMLIB = True
except ImportError:
    HAS_RTMLIB = False
    print("[WARNING] rtmlib not installed. Pose bounds detection will be disabled.")

def test_camera():
    # Use DirectShow backend for camera access
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Camera failed to open")
        return

    # Set lower resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Camera is working. Press 'q' to exit.")

    wb = None
    if HAS_RTMLIB:
        print("Initializing RTMPose Wholebody model for human pose bounds detection...")
        wb = Wholebody(to_openpose=False, backend="onnxruntime", device="cpu")

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        frame = cv2.flip(frame, 1)

        if wb is not None:
            # Extract keypoints
            keypoints, scores = wb(frame)
            
            if keypoints is not None and len(keypoints) > 0:
                # Select best person
                mean_scores = scores.mean(axis=1) if scores.ndim == 2 else 0
                best_idx = np.argmax(mean_scores) if scores.ndim == 2 else 0
                pk = keypoints[best_idx]
                
                # Filter points by confidence
                valid_mask = scores[best_idx] >= 0.3 if scores.ndim == 2 else np.ones(pk.shape[0], dtype=bool)
                valid_pts = pk[valid_mask]

                if len(valid_pts) > 0:
                    # Draw Human Pose Bounds (Bounding Box)
                    x_min = int(np.min(valid_pts[:, 0]))
                    y_min = int(np.min(valid_pts[:, 1]))
                    x_max = int(np.max(valid_pts[:, 0]))
                    y_max = int(np.max(valid_pts[:, 1]))
                    
                    # Add padding
                    pad = 20
                    x_min = max(0, x_min - pad)
                    y_min = max(0, y_min - pad)
                    x_max = min(frame.shape[1], x_max + pad)
                    y_max = min(frame.shape[0], y_max + pad)
                    
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                    cv2.putText(frame, "Human Pose Bounds", (x_min, y_min - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                    # Draw center point of the person bounding box
                    cx = (x_min + x_max) // 2
                    cy = (y_min + y_max) // 2
                    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                
        fps = 1.0 / max(time.time() - t0, 1e-6)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Camera Test - Pose Bounds Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_camera()