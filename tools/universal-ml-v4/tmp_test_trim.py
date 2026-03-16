import numpy as np
import sys
sys.path.append('.')
from src.data.processors.asl import _trim_resting_frames

# Create dummy (T, 86, 7) array
T = 100
kp = np.zeros((T, 86, 7), dtype=np.float32)

# Set some velocity (ch 3,4,5) at wrists (ch 4,5) in the middle frames (30 to 70)
kp[30:70, [4, 5], 3:6] = 0.05
# Set confidence
kp[:, [4, 5], 6] = 1.0

trimmed = _trim_resting_frames(kp, pad=5)
print(f"Original shape: {kp.shape}")
print(f"Trimmed shape: {trimmed.shape}")
print("Expected around ~50 frames (40 active + 2*5 pad).")
