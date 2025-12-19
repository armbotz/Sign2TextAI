import os
# Suppress logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import mediapipe as mp
import numpy as np
from typing import List, Dict, Any

class MediaPipeWrapper:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1, # 1 is balanced for CPU
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            refine_face_landmarks=True # Important for detailed face mesh
        )

    def process(self, image: np.ndarray, frame_index: int) -> Dict[str, Any]:
        """
        Process a single RGB image and return structured landmark data.
        Returns:
            {
                'frame_index': int,
                'pose': [{'x':.., 'y':.., 'z':..}, ...],
                'face': [...],
                'left_hand': [...],
                'right_hand': [...]
            }
        """
        # MediaPipe expects RGB
        results = self.holistic.process(image)
        
        frame_data = {
            'frame_index': frame_index,
            'pose': [],
            'face': [],
            'left_hand': [],
            'right_hand': []
        }
        
        # Helper to extract
        def extract(landmarks, key, include_visibility=False):
            if landmarks:
                for lm in landmarks.landmark:
                    data = {
                        'x': lm.x,
                        'y': lm.y,
                        'z': lm.z,
                    }
                    if include_visibility:
                        data['visibility'] = getattr(lm, 'visibility', 0.0)
                    frame_data[key].append(data)

        extract(results.pose_landmarks, 'pose', include_visibility=True)
        extract(results.face_landmarks, 'face')
        extract(results.left_hand_landmarks, 'left_hand')
        extract(results.right_hand_landmarks, 'right_hand')
        
        return frame_data
        
    def close(self):
        self.holistic.close()
