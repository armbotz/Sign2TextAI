# MediaPipe Selected Indices (86 Points Total)

This document defines the specific subset of MediaPipe Holistics landmarks used in the ASL Citizen processing pipeline. We flatten these into a specific order for storage in Parquet files.

## Total Count: 86
- **Pose**: 8 points
- **Face**: 36 points (Grammar subset)
- **Left Hand**: 21 points (All)
- **Right Hand**: 21 points (All)

## Index Mapping

### Pose (8 Points)
Indices are relative to the standard MediaPipe Pose landmark list (0-32).
```python
POSE_INDICES = [11, 12, 13, 14, 15, 16, 23, 24]
# Shoulders (11, 12), Elbows (13, 14), Wrists (15, 16), Hips (23, 24)
```

### Face (36 Points)
Indices are relative to the standard MediaPipe Face Mesh (0-467). These points focus on eyebrows, eyes, lips, and face outline, which are crucial for grammatical non-manual markers in ASL.
```python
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
```

### Hands (42 Points)
We use all 21 points for each hand.
- **Left Hand**: 0-20
- **Right Hand**: 0-20

## Flattened Storage Format
When stored in the Arrow/Parquet files, the extraction logic essentially concatenates them in this order:
1. **Pose** (8)
2. **Face** (36)
3. **Left Hand** (21)
4. **Right Hand** (21)

This results in a tensor of shape `(Time, 86, Coordinates)`.
