import numpy as np
from typing import Dict, Any, List
from ..core.processor import BaseProcessor

class SelectionProcessor(BaseProcessor):
    """
    Selects specific landmarks from the full 543-point set.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Define indices to keep (Hardcoded for now, could be configurable)
        self.pose_indices = list(range(0, 33))
        self.face_indices = list(range(33, 501))
        self.lh_indices = list(range(501, 522))
        self.rh_indices = list(range(522, 543))
        
        # 1. POSE (8 Points)
        self.selected_pose_indices = [11, 12, 13, 14, 15, 16, 23, 24]
        
        # 2. FACE (36 Points) - Grammar Subset
        self.selected_face_local_indices = [
            # -- BROWS (10) --
            336, 296, 334, 293, 300, # Left
            107, 66, 105, 63, 70,    # Right
            # -- EYES (8) --
            362, 263, 386, 374,      # Left
            33, 133, 159, 145,       # Right
            # -- LIPS (14) --
            61, 291,                 # Corners
            37, 0, 267,              # Upper Center
            40, 270,                 # Upper Mid
            17,                      # Lower Center
            84, 314, 181, 405,       # Lower Curves
            146, 375,                # Mid-lateral
            # -- OVAL (4) --
            152, 10, 234, 454        # Chin, Forehead, Cheeks
        ]
        self.selected_face_indices = [i + 33 for i in self.selected_face_local_indices]
        
        # Keep all hands (21 + 21 = 42)
        self.selected_indices = (
            self.selected_pose_indices + 
            self.selected_face_indices + 
            self.lh_indices + 
            self.rh_indices
        )
        self.num_selected = len(self.selected_indices)

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Selects specific landmarks.
        Expected data['keypoints']: (T, 543, C)
        """
        if 'keypoints' not in data:
            return data
            
        kps = data['keypoints']
        # Ensure shape matches expectation if possible, or just select on axis 1
        if kps.shape[1] != 543:
            # Maybe already selected?
            return data
            
        data['keypoints'] = kps[:, self.selected_indices, :]
        return data
