import numpy as np
from typing import List

class FeatureSelector:
    """
    Selects specific landmarks from the full 543-point set.
    Reduces dimensionality by removing redundant face points and lower body.
    """
    def __init__(self):
        # Define indices to keep
        # Total: 543 points.
        # 0-32: Pose (33)
        # 33-500: Face (468) -> 33 + 468 = 501
        # 501-521: Left Hand (21) -> 501 + 21 = 522
        # 522-542: Right Hand (21) -> 522 + 21 = 543
        
        self.pose_indices = list(range(0, 33))
        self.face_indices = list(range(33, 501))
        self.lh_indices = list(range(501, 522))
        self.rh_indices = list(range(522, 543))
        
        # 1. POSE (8 Points)
        # Shoulders (11,12), Elbows (13,14), Wrists (15,16), Hips (23,24)
        self.selected_pose_indices = [11, 12, 13, 14, 15, 16, 23, 24]
        
        # 2. FACE (42 Points) - Grammar Subset
        self.selected_face_local_indices = [
            # -- BROWS (10) --
            336, 296, 334, 293, 300, # Left
            107, 66, 105, 63, 70,    # Right
            
            # -- EYES (8) --
            362, 263, 386, 374,      # Left
            33, 133, 159, 145,       # Right
            
            # -- LIPS (20) --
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
        # self.selected_indices.sort() # REMOVED: Keep semantic order (Pose -> Face -> Hands)
        
        self.num_selected = len(self.selected_indices)
        # print(f"FeatureSelector: Reducing 543 landmarks -> {self.num_selected} landmarks (Pose=8, Face=42, Hands=42).")

    def process(self, keypoints: List[float], num_frames: int) -> List[float]:
        """
        Selects specific landmarks from the flattened list.
        """
        # Reshape to (Frames, 543, 3)
        # Input is flattened (Frames * 543 * 3)
        kps = np.array(keypoints).reshape(num_frames, 543, 3)
        
        # Select indices
        kps_selected = kps[:, self.selected_indices, :]
        
        # Flatten back
        return kps_selected.flatten().tolist()
