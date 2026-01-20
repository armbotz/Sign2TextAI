import torch
import numpy as np
import itertools

class MediaPipe86Graph:
    """
    Adjacency Matrix for the 86-point MediaPipe subset.
    Strategy: 'uniform' (K=1) or 'distance' (K=2, Self + Neighbors).
    """
    def __init__(self, strategy='distance'):
        self.strategy = strategy
        self.num_nodes = 86
        self.edges = self._get_edges()
        self.A = self._get_adjacency_matrix()

    def _get_edges(self):
        edges = []
        
        # --- 1. POSE (0-7) ---
        # 0:L_Shoulder, 1:R_Shoulder, 2:L_Elbow, 3:R_Elbow, 4:L_Wrist, 5:R_Wrist, 6:L_Hip, 7:R_Hip
        pose_edges = [
            (0, 1), (0, 2), (2, 4), (1, 3), (3, 5), # Arms
            (6, 7), (0, 6), (1, 7)                  # Torso
        ]
        edges.extend(pose_edges)

        # --- 2. HANDS (44-64 LH, 65-85 RH) ---
        # Wrist is the first node of each hand block
        for start_idx in [44, 65]:
            # Wrist (0) to Knuckles (1, 5, 9, 13, 17)
            edges.extend([(start_idx, start_idx+i) for i in [1, 5, 9, 13, 17]])
            # Finger Segments (1-2-3-4, etc.)
            for i in range(5):
                base = start_idx + 1 + i*4
                edges.extend([(base, base+1), (base+1, base+2), (base+2, base+3)])

        # --- 3. FACE (8-43) ---
        # [CRITICAL FIX] The selection.py indices are not sorted by contour.
        # Sequential connection creates spaghetti. 
        # Better Strategy: Connect all face points to a "Face Center" anchor 
        # or rely on the GCN aggregating local clusters implicitly.
        # Here, we connect them to the 'Chin' (Node 40) and 'Nose' (Node 8+33?? No, let's use Chin).
        # Actually, let's just fully connect the local features (Eyes, Lips) to themselves 
        # using the group ranges from your selection.py logic.
        
        face_start = 8
        # Brows (10 pts): 8-17
        edges.extend([(face_start+i, face_start+i+1) for i in range(9)]) # Linear chain
        # Eyes (8 pts): 18-25. 
        # Connect all eye points to each other (clique) to ensure info flow
        # without worrying about contour order.
        eye_l = range(face_start+10, face_start+14)
        eye_r = range(face_start+14, face_start+18)
        edges.extend(list(itertools.combinations(eye_l, 2)))
        edges.extend(list(itertools.combinations(eye_r, 2)))
        
        # --- 4. STITCHING (The Glue) ---
        # Chin (40) to Shoulders (0, 1)
        edges.append((40, 0))
        edges.append((40, 1))
        # Wrists (4, 5) to Hand Starts (44, 65)
        edges.append((4, 44))
        edges.append((5, 65))

        return edges

    def get_adjacency_matrix(self):
        return self.A

    def _get_adjacency_matrix(self):
        num_node = self.num_nodes
        A = np.zeros((num_node, num_node))
        
        # Build symmetric adjacency
        for i, j in self.edges:
            A[j, i] = 1
            A[i, j] = 1

        # [CRITICAL FIX] Valid Spatial Strategies
        if self.strategy == 'uniform':
            # K=1: Normalized A (including self-loops)
            A_norm = self._normalize_digraph(A + np.eye(num_node))
            A = A_norm[np.newaxis, :, :] # (1, V, V)
            
        elif self.strategy == 'distance' or self.strategy == 'spatial':
            # K=2: Partition into (Self, Neighbors)
            # This is standard for graphs where "Center of Gravity" is hard to define.
            A_self = np.eye(num_node)
            A_neighbor = self._normalize_digraph(A) # A without self-loops
            A = np.stack((A_self, A_neighbor)) # (2, V, V)

        return torch.FloatTensor(A)

    def _normalize_digraph(self, A):
        Dl = np.sum(A, 0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i]**(-1)
        AD = np.dot(A, Dn)
        return AD
