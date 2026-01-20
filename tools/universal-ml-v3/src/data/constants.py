
from typing import List

# 86 Points Total
# Pose: 8
POSE_INDICES = [11, 12, 13, 14, 15, 16, 23, 24]

# Face: 36 (Grammar Subset)
FACE_INDICES = [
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

# Hands: 42 (All)
# Left Hand (21)
LH_INDICES = list(range(0, 21))
# Right Hand (21)
RH_INDICES = list(range(0, 21))

# Re-calculated selections based on standard MediaPipe Flattening:
# Pose: 0-32 (33)
# Face: 33-500 (468) -> Range(33, 501)
# LH: 501-521 (21) -> Range(501, 522)
# RH: 522-542 (21) -> Range(522, 543)

MP_POSE_START = 0
MP_FACE_START = 33
MP_LH_START = 501
MP_RH_START = 522

SELECTED_POSE_INDICES = POSE_INDICES
SELECTED_FACE_INDICES = [i + MP_FACE_START for i in FACE_INDICES]
SELECTED_LH_INDICES = list(range(MP_LH_START, MP_LH_START + 21))
SELECTED_RH_INDICES = list(range(MP_RH_START, MP_RH_START + 21))

# Final Flattened Indices List
SELECTED_INDICES: List[int] = sorted(
    SELECTED_POSE_INDICES + 
    SELECTED_FACE_INDICES + 
    SELECTED_LH_INDICES + 
    SELECTED_RH_INDICES
)
