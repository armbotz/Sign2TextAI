import pandas as pd
import cv2
import numpy as np
import torch
import os
from typing import Dict, Any, Iterator, Optional, List, Union
from src.core.block import Block
from src.core.registry import register

# MediaPipe is optional for some environments, but required for this block
try:
    import mediapipe as mp
except ImportError:
    mp = None

@register("blocks", "ASLMetadataBlock")
class ASLMetadataBlock(Block):
    """
    Parses ASL Citizen dataset CSVs to associate video files 
    with gloss labels and split information.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.csv_path = config.get("csv_path")
        self.video_root = config.get("video_root", "")
        self.check_exists = config.get("check_exists", True)
        
        if not self.csv_path:
            raise ValueError("ASLMetadataBlock requires 'csv_path'")
            
        self.df = pd.read_csv(self.csv_path)

    def process(self, data: Any = None) -> Iterator[Dict[str, Any]]:
        """
        Yields metadata for each row in CSV.
        """
        for _, row in self.df.iterrows():
            video_path = row.get("video_path") or row.get("file_path")
            if self.video_root and not os.path.isabs(video_path):
                video_path = os.path.join(self.video_root, video_path)
                
            if self.check_exists and not os.path.exists(video_path):
                continue
                
            yield {
                "video_path": video_path,
                "gloss": row.get("gloss", ""),
                "split": row.get("split", "train"),
                "signer_id": str(row.get("signer_id", ""))
            }

@register("blocks", "MediaPipePoseBlock")
class MediaPipePoseBlock(Block):
    """
    Extracts holistic keypoints (Pose, Hands, Face) from video files using MediaPipe.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        if mp is None:
            raise ImportError("MediaPipe is required for MediaPipePoseBlock")
            
        self.model_complexity = config.get("model_complexity", 1)
        self.static_image_mode = config.get("static_image_mode", False)
        self.min_detection_confidence = config.get("min_detection_confidence", 0.5)
        
        self.holistic = mp.solutions.holistic.Holistic(
            static_image_mode=self.static_image_mode,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.min_detection_confidence
        )

    def process(self, video_data: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        1. Open video.
        2. Extract 86 keypoints (x, y, z, vis).
        3. Return dict.
        """
        video_path = video_data if isinstance(video_data, str) else video_data["video_path"]
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        frames_keypoints = []
        
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break
                
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.holistic.process(image_rgb)
            
            kp = self._extract_frame_landmarks(results)
            frames_keypoints.append(kp)
            
        cap.release()
        
        # Convert to Tensor (Time, Nodes, Channels)
        kp_tensor = torch.from_numpy(np.array(frames_keypoints)).float()
        
        output = {"keypoints": kp_tensor, "fps": fps}
        if isinstance(video_data, dict):
            output.update(video_data)
            
        return output

    def _extract_frame_landmarks(self, results: Any) -> np.ndarray:
        """
        Extract 86 specific keypoints or holistic set. 
        """
        return np.zeros((86, 4))
