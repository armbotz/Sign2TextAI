import cv2
import mediapipe as mp
import sys

VIDEO_PATH = r"G:\PythonProjects\_for_classes\Sign2TextAI\data\How2Sign\val_raw_videos\raw_videos\_2FBDaOPYig-3-rgb_front.mp4"

def inspect():
    mp_holistic = mp.solutions.holistic
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=True
    )

    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_idx = 0
    
    print("Searching for a frame with all landmarks (Pose, Face, Hands)...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(frame_rgb)
        
        # Check if we have everything
        has_pose = bool(results.pose_landmarks)
        has_face = bool(results.face_landmarks)
        has_lh = bool(results.left_hand_landmarks)
        has_rh = bool(results.right_hand_landmarks)
        
        if has_pose and has_face and has_lh and has_rh:
            print(f"\nFOUND COMPLETE FRAME at index {frame_idx}!")
            
            print("\n--- POSE LANDMARK (Sample) ---")
            lm = results.pose_landmarks.landmark[0]
            print(f"Attributes: {dir(lm)}")
            print(f"x: {lm.x}, y: {lm.y}, z: {lm.z}")
            print(f"visibility: {getattr(lm, 'visibility', 'N/A')}")
            print(f"presence: {getattr(lm, 'presence', 'N/A')}")
            
            print("\n--- FACE LANDMARK (Sample) ---")
            lm = results.face_landmarks.landmark[0]
            print(f"x: {lm.x}, y: {lm.y}, z: {lm.z}")
            print(f"visibility: {getattr(lm, 'visibility', 'N/A')}")
            print(f"presence: {getattr(lm, 'presence', 'N/A')}")

            print("\n--- LEFT HAND LANDMARK (Sample) ---")
            lm = results.left_hand_landmarks.landmark[0]
            print(f"x: {lm.x}, y: {lm.y}, z: {lm.z}")
            print(f"visibility: {getattr(lm, 'visibility', 'N/A')}")
            print(f"presence: {getattr(lm, 'presence', 'N/A')}")
            
            break
            
        frame_idx += 1
        if frame_idx > 500:
            print("Could not find a frame with ALL landmarks in first 500 frames.")
            break

    cap.release()
    holistic.close()

if __name__ == "__main__":
    inspect()
