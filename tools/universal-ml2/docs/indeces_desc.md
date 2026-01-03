The code from selection.py from data processing pipeline is as follows:
```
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

```




Here are the exact flattened indices for my data (Total Dimension: 1147).

They are stored inside te parquet shards in data\processed_data
Train shards: data\processed_data\train_*.parquet
Validation shards: data\processed_data\val_*.parquet
Data manifest for the parquets: data\processed_data\dataset_manifest.json

A. Landmarks Section (Indices 0 - 859)
Each landmark occupies 10 contiguous indices (Channels: x, y, z, vx, vy, vz, ax, ay, az, confidence).

Body Part	Point Count	Start Index	End Index
Pose (Body)	8 points	0	79
Face	36 points	80	439
Left Hand	21 points	440	649
Right Hand	21 points	650	859
B. Geometry Section (Indices 860 - 1146)
These features are concatenated in the following order:

1. Static Bone Vectors (Limbs & Fingers)
Vector = Child - Parent (3D: x, y, z)

Indices: 860 to 997 (46 bones $\times$ 3 dims = 138 values)
Includes: Arms, Torso, and all Finger segments for both hands.
2. Face "Star" Vectors
Vector = Landmark - FaceCentroid (3D: x, y, z)

Indices: 998 to 1105 (36 vectors $\times$ 3 dims = 108 values)
3. Joint Angles (Cosine Similarity)
Scalar value (-1.0 to 1.0)

Indices: 1106 to 1137 (32 angles $\times$ 1 dim = 32 values)
Includes: Elbows and Finger joints.
4. Interaction Vectors
Vector = B - A (3D: x, y, z)

Indices: 1138 to 1146 (3 vectors $\times$ 3 dims = 9 values)
1138-1140: Right Wrist $\leftrightarrow$ Left Wrist
1141-1143: Right Wrist $\leftrightarrow$ Face Center
1144-1146: Left Wrist $\leftrightarrow$ Face Center