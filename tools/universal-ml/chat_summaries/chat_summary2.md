# Chat Summary 2: Encoder-Decoder Optimization & Architecture Search

**Date**: 2025-12-16
**Status**: Pivot to Feature Engineering

## 1. Objectives & Attempts
The primary goal was to make the **Encoder-Decoder** architecture work effectively, overcoming "Posterior Collapse" (Decoder ignoring Encoder) and later addressing "Memorization" (Overfitting despite regularization).

### What Worked (Technical Successes)
1.  **"Blind Decoder" Strategy**: 
    *   Forcing the decoder to rely on the encoder by masking **90%** of its input tokens (scheduled 0.9 -> 0.2) successfully forced attention to the encoder.
    *   Result: Validation Loss dropped to ~4.5 (best seen), confirmed via Attention Maps.
    *   *Conclusion*: We solved the posterior collapse mechanism.
    
2.  **Optimized GCN Implementation**:
    *   Rewrote `ShiftGCN` to use `(N, C, T, V)` channel-first memory layout and `Conv2d` operations.
    *   Result: Reduced training time from 20 minutes/epoch (bugged) back to standard ~2 minutes/epoch.
    
3.  **Dual-Stream Architectures**:
    *   Successfully implemented both **GCN-based** and **Conformer-based** Dual Encoders that split input into **Hands (42)** and **Body (44)** streams.
    *   Verified end-to-end flow, fusion, and masking propagation.

### What Didn't Work (Performance Issues)
1.  **High Regularization Attempts**:
    *   Increasing dropout (0.3), weight decay, and scheduled sampling did **not** prevent overfitting. The model loss curves consistently look like "delayed overfitting" rather than true generalization.
    
2.  **Dual-Encoder Generalization**:
    *   Splitting Hands/Body did **not** magically fix the learning plateau.
    *   Both `ShiftGCN` (Graph) and `DualConformer` (Attention) converged to similar "memorization" limits (Val Loss ~5.0 -> 4.5 then plateau).
    *   *Diagnosis*: The model is struggling to extract meaningful generalized features from the **raw input coordinates**.

## 2. The Core Problem: Coordinate Ambiguity
We identified that feeding **Raw Normalized Coordinates** `(x, y)` is the root cause of the inefficiency.
*   **Ambiguity**: A hand at (0.5, 0.5) vs (0.6, 0.6) looks "different" to a coordinate-based model, forcing it to waste capacity learning invariance.
*   **Result**: The model memorizes training example positions instead of learning the *shape* of the sign.

## 3. Future Roadmap: Invariant Feature Engineering
**Recommendation**: Do NOT continue training on raw coordinates. Do NOT scrape more data yet.

### Step 1: Pre-Process Invariant Features (Offline)
Modify the data processing pipeline (`asl-data-processing`) to compute and **save** explicit features to disk (Parquet). Avoid on-the-fly calculation overhead.

**New Feature Set:**
1.  **Bone Vectors**: Direction unit vectors between connected joints (e.g., Wrist->ThumbBase). Rotationally invariant if relative to a root.
2.  **Joint Angles**: The angle between 3 points (e.g., Elbow Angle). This is fully scale/translation invariant.
3.  **Relative Distances**: 
    *   `Dist(LeftHand, RightHand)`
    *   `Dist(Hand, Face)`
    *   `Dist(ThumbTip, IndexTip)`
    
### Step 2: Simplified Training
1.  Load these pre-computed "Rich Features" instead of raw (x,y).
2.  Train a simpler **Single Conformer** first to verify generalization.
3.  Resume Dual-Encoder experiments only if Single Conformer hits a capacity ceiling.
