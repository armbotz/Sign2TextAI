import cv2
import mediapipe as mp
import time
import psutil
import os
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
from visualizer import MemoryVisualizer

class ExperimentRunner:
    def __init__(self, video_path: Path, config: Dict[str, Any], output_dir: Path):
        self.video_path = video_path
        self.config = config
        self.output_dir = output_dir
        self.process = psutil.Process(os.getpid())

    def run(self) -> Dict[str, Any]:
        # Initialize MediaPipe
        mp_holistic = mp.solutions.holistic
        holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=self.config['model_complexity'],
            refine_face_landmarks=self.config['refine_face_landmarks'],
            min_detection_confidence=self.config['min_detection_confidence'],
            min_tracking_confidence=self.config['min_tracking_confidence']
        )

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {self.video_path}")

        visualizer = MemoryVisualizer()
        
        frame_count = 0
        total_inference_time = 0
        total_cpu_usage = 0
        
        # Stats
        total_face_landmarks = 0
        frames_with_hands = 0

        # Warmup CPU measurement
        self.process.cpu_percent()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Measure Inference
            start_time = time.time()
            results = holistic.process(frame_rgb)
            end_time = time.time()
            
            inference_time = end_time - start_time
            total_inference_time += inference_time
            
            # Measure CPU (snapshot)
            cpu_usage = self.process.cpu_percent()
            total_cpu_usage += cpu_usage

            # Collect Quality Stats
            landmarks = {}
            if results.pose_landmarks:
                landmarks['pose'] = [{'x': lm.x, 'y': lm.y, 'z': lm.z} for lm in results.pose_landmarks.landmark]
            
            if results.face_landmarks:
                landmarks['face'] = [{'x': lm.x, 'y': lm.y, 'z': lm.z} for lm in results.face_landmarks.landmark]
                total_face_landmarks += len(results.face_landmarks.landmark)
                
            if results.left_hand_landmarks:
                landmarks['left_hand'] = [{'x': lm.x, 'y': lm.y, 'z': lm.z} for lm in results.left_hand_landmarks.landmark]
                frames_with_hands += 1
                
            if results.right_hand_landmarks:
                landmarks['right_hand'] = [{'x': lm.x, 'y': lm.y, 'z': lm.z} for lm in results.right_hand_landmarks.landmark]
                frames_with_hands += 1 # Count each hand separately or just "has hands"? Let's count instances.

            # Visualization
            visualizer.draw(frame, landmarks)
            
            frame_count += 1

        cap.release()
        holistic.close()

        # Save Video
        viz_filename = f"viz_c{self.config['model_complexity']}_refine{self.config['refine_face_landmarks']}_conf{self.config['min_detection_confidence']}.mp4"
        visualizer.save(self.output_dir / viz_filename)

        # Calculate Metrics
        avg_fps = frame_count / total_inference_time if total_inference_time > 0 else 0
        avg_cpu = total_cpu_usage / frame_count if frame_count > 0 else 0
        avg_face_lms = total_face_landmarks / frame_count if frame_count > 0 else 0
        
        return {
            **self.config,
            'fps': avg_fps,
            'avg_cpu_percent': avg_cpu,
            'avg_face_landmarks': avg_face_lms,
            'frames_with_hands': frames_with_hands,
            'total_frames': frame_count,
            'viz_file': viz_filename
        }
