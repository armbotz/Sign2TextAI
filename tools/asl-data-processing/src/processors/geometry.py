import numpy as np
from typing import Dict, Any, List, Tuple
from ..core.processor import BaseProcessor
import warnings

class GeometryProcessor(BaseProcessor):
    """
    Computes invariant geometric features:
    1. Bone Vectors (Child - Parent)
    2. Joint Angles (Cosine similarity between adjacent bones)
    3. Interaction Vectors (Relative positions of critical points)
    
    Topology:
    - Pose (8 pts): Limbs (Shoulders->Elbows->Wrists, Shoulders->Hips)
    - Face (36 pts): Star Topology (All points connected to Face Centroid 'Nose')
    - Hands (21 pts ea): Standard Tree Topology (Wrist -> Fingers)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.epsilon = 1e-6
        
        # Define Indices based on SelectionProcessor output (86 points)
        # Pose: 0-7
        # Face: 8-43
        # LH: 44-64
        # RH: 65-85
        
        # --- 1. Bone Definitions (Parent, Child) ---
        self.bones: List[Tuple[int, int]] = []
        self.angle_triplets: List[Tuple[int, int, int]] = [] # (Parent, Middle, Child) for cos angle
        
        # A. POSE (indices 0-7)
        # L.Shldr(0), R.Shldr(1), L.Elbow(2), R.Elbow(3), L.Wrist(4), R.Wrist(5), L.Hip(6), R.Hip(7)
        pose_bones = [
            (0, 2), (2, 4), # Left Arm
            (1, 3), (3, 5), # Right Arm
            (0, 6), (1, 7)  # Torso Sides
        ]
        self.bones.extend(pose_bones)
        
        # Pose Angles (At Elbows)
        # Vec1: Shldr->Elbow (0->2), Vec2: Elbow->Wrist (2->4). Angle at 2.
        self.angle_triplets.extend([
            (0, 2, 4), # Left Elbow
            (1, 3, 5)  # Right Elbow
        ])
        
        # B. HANDS (Left: 44+, Right: 65+)
        # Structure per hand (0 is wrist):
        # Thumb: 0->1->2->3->4
        # Index: 0->5->6->7->8
        # Middle: 0->9->10->11->12
        # Ring: 0->13->14->15->16
        # Pinky: 0->17->18->19->20
        
        def add_hand_topology(start_idx: int):
            # Wrist is start_idx
            finger_chains = [
                [0, 1, 2, 3, 4],       # Thumb
                [0, 5, 6, 7, 8],       # Index
                [0, 9, 10, 11, 12],    # Middle
                [0, 13, 14, 15, 16],   # Ring
                [0, 17, 18, 19, 20]    # Pinky
            ]
            
            for chain in finger_chains:
                # Convert to global indices
                global_chain = [i + start_idx for i in chain]
                
                # Add Bones
                for i in range(len(global_chain) - 1):
                    parent = global_chain[i]
                    child = global_chain[i+1]
                    self.bones.append((parent, child))
                    
                # Add Angles (at i, where i is 1..len-2)
                # Angle between (i-1 -> i) and (i -> i+1)
                for i in range(1, len(global_chain) - 1):
                    p = global_chain[i-1]
                    m = global_chain[i]
                    c = global_chain[i+1]
                    self.angle_triplets.append((p, m, c))
                    
        add_hand_topology(44) # Left Hand
        add_hand_topology(65) # Right Hand
        
        # C. FACE (8-43) - Star Topology
        # Note: We calculate Centroid dynamically, so we can't define static (parent, child) pairs
        # where parent is an index. We will handle Face Bones separately in process().
        # Face indices
        self.face_indices = list(range(8, 44))
        
        # Build index arrays for fast indexing (Pose + Hands)
        self.static_bone_parents = np.array([p for p, c in self.bones])
        self.static_bone_children = np.array([c for p, c in self.bones])
        
        self.angle_p = np.array([p for p, m, c in self.angle_triplets])
        self.angle_m = np.array([m for p, m, c in self.angle_triplets])
        self.angle_c = np.array([c for p, m, c in self.angle_triplets])

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Computes geometry features.
        """
        if 'coords_2d' not in data:
            return data
            
        # (T, N, 2)
        coords = data['coords_2d']
        T, N, _ = coords.shape
        
        features_list = []
        
        # 1. Static Bones (Pose + Hands)
        # Vector = Child - Parent
        parents = coords[:, self.static_bone_parents, :]
        children = coords[:, self.static_bone_children, :]
        static_bones = children - parents # (T, num_static_bones, 2)
        features_list.append(static_bones.reshape(T, -1))
        
        # 2. Face Star Bones
        # Centroid of face points
        face_pts = coords[:, self.face_indices, :] # (T, 36, 2)
        face_centroid = np.mean(face_pts, axis=1, keepdims=True) # (T, 1, 2)
        
        # Vectors from Centroid to each Face Point
        # (T, 36, 2)
        face_bones = face_pts - face_centroid
        features_list.append(face_bones.reshape(T, -1))
        
        # 3. Joint Angles (Pose + Hands)
        # Cosine similarity between adjacent bones: (M-P) and (C-M)
        # Vec1 = M - P
        # Vec2 = C - M
        p_pts = coords[:, self.angle_p, :]
        m_pts = coords[:, self.angle_m, :]
        c_pts = coords[:, self.angle_c, :]
        
        vec1 = m_pts - p_pts # (T, num_angles, 2)
        vec2 = c_pts - m_pts
        
        # Normalize vectors for cosine
        norm1 = np.linalg.norm(vec1, axis=2)
        norm2 = np.linalg.norm(vec2, axis=2)
        
        # Safety: Add epsilon to avoid divide by zero
        norm1 = np.maximum(norm1, self.epsilon)
        norm2 = np.maximum(norm2, self.epsilon)
        
        # Dot product
        dot = np.sum(vec1 * vec2, axis=2) # (T, num_angles)
        
        cosine_sim = dot / (norm1 * norm2)
        
        # Clip for numerical stability (though cosine should be -1..1)
        cosine_sim = np.clip(cosine_sim, -1.0, 1.0)
        
        features_list.append(cosine_sim) # (T, num_angles)
        # 4. Expressions & NMM (Non-Manual Markers) as per PRD
        # Brow to Eye distances (Furrowing)
        # L Brow (8-12), L Eye (18-21) -> inner brow is 8, inner eye is 19
        l_brow_inner = coords[:, 8:9, :]
        r_brow_inner = coords[:, 13:14, :]
        l_eye_inner = coords[:, 19:20, :]
        r_eye_inner = coords[:, 23:24, :]
        
        nmm_l_furrow = l_brow_inner - l_eye_inner
        nmm_r_furrow = r_brow_inner - r_eye_inner
        nmm_brow_dist = l_brow_inner - r_brow_inner
        
        # 5. Interactions (Contact Point Detection as per PRD)
        # Wrists
        rw = coords[:, 65:66, :] # (T, 1, 2)
        lw = coords[:, 44:45, :]
        
        # Fingertips
        l_index_tip = coords[:, 52:53, :] # 44 + 8
        r_index_tip = coords[:, 73:74, :] # 65 + 8
        l_thumb_tip = coords[:, 48:49, :] # 44 + 4
        r_thumb_tip = coords[:, 69:70, :] # 65 + 4
        
        # Torso / reference points (Torso Center)
        l_shoulder = coords[:, 0:1, :]
        r_shoulder = coords[:, 1:2, :]
        chest = (l_shoulder + r_shoulder) / 2.0
        
        # Hand-to-Hand
        int_ww = rw - lw # Wrist to Wrist
        int_ii = r_index_tip - l_index_tip # Index to Index
        
        # Hand-to-Face
        int_rwf = rw - face_centroid
        int_lwf = lw - face_centroid
        int_rif = r_index_tip - face_centroid
        int_lif = l_index_tip - face_centroid
        
        # Hand-to-Chest
        int_rwc = rw - chest
        int_lwc = lw - chest
        
        interactions = np.concatenate([
            nmm_l_furrow, nmm_r_furrow, nmm_brow_dist,
            int_ww, int_ii,
            int_rwf, int_lwf, int_rif, int_lif,
            int_rwc, int_lwc
        ], axis=1) # (T, 11, 2)
        
        features_list.append(interactions.reshape(T, -1))
        
        # Concatenate all Geometry Features
        # Total D_geo = 92 (static) + 72 (face) + 32 (angles) + 22 (interactions) = 218
        
        geo_features = np.concatenate(features_list, axis=1).astype(np.float32)
        
        data['geometry'] = geo_features
        
        return data
