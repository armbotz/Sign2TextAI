Here are the exact flattened indices for your data (Total Dimension: 1147).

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