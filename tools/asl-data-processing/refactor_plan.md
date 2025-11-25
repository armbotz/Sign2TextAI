# Refactor Plan: ASL Data Processing Pipeline

**Goal**: Repurpose `tools/asl-training` into `tools/asl-data-processing`, a dedicated tool for cleaning, normalizing, and optimizing the dataset for the Universal ML Framework.

## 1. Cleanup & Restructuring
-   **Rename Folder**: `tools/asl-training` -> `tools/asl-data-processing`
-   **Environment**: Use the existing `.venv` inside the folder. Update `pyproject.toml` to remove training dependencies (torch-lightning, etc.) and focus on data processing (pandas, pyarrow, numpy, tqdm).
-   **Remove Legacy Training Code**:
    -   `src/train.py`
    -   `src/engine.py`
    -   `src/models/` (Legacy models)
    -   `src/sweep.py` (Legacy sweep)
-   **Keep**:
    -   `src/preprocess.py` (Core logic)
    -   `src/config.py`
    -   `configs/`
    -   `src/analyze_data.py` (Valuable for future checks)

## 2. Advanced Preprocessing Strategy

### A. Feature Selection (Dimensionality Reduction)
The current 543 landmarks (1629 features) contain massive redundancy.
-   **Face**: Reduce 468 points -> ~40-60 key points (Eyes, Eyebrows, Lips, Jawline). The cheeks and forehead don't convey much sign language information.
-   **Pose**: Keep upper body, discard legs/feet (often not visible or relevant).
-   **Hands**: Keep all 21 points (critical).

### B. Missing Data Handling (Imputation)
Analysis showed **0.02% (349 frames)** have missing Pose data.
-   **Strategy**: Do **NOT** drop frames/videos.
-   **Action**: Use **Linear Interpolation** (or Forward/Backward Fill for edge cases) to fill missing landmarks based on temporal neighbors.
-   **Nose Check**: Analysis confirmed that if Pose exists, Nose exists. So centering on Nose is safe *after* imputation.

### C. Normalization (The "Relative" Shift)
Current data is raw `[0, 1]` relative to the camera frame.
-   **Center**: Subtract the **Nose** coordinates from all other points.
    -   $P_{new} = P_{old} - P_{nose}$
    -   Makes data invariant to signer's position.
-   **Scale**: Divide by **Shoulder Width**.
    -   $Scale = ||P_{left\_shoulder} - P_{right\_shoulder}||$
    -   $P_{final} = P_{new} / Scale$
    -   Makes data invariant to zoom/distance.

### D. Bias Mitigation & Robustness
-   **Aspect Ratio**: Ensure X and Y scaling preserves the sign shape (don't distort hand shapes if camera aspect ratio changes).

## 3. Implementation Steps
1.  **Rename & Clean**: Execute folder rename and file deletions. Update `pyproject.toml`.
2.  **Update Config**: Set default `num_workers = 4` for efficiency.
3.  **Implement `Imputer`**: Class to handle the interpolation of missing frames.
4.  **Implement `FeatureSelector`**: Class to filter indices.
5.  **Implement `Normalizer`**: Class for Centering/Scaling.
6.  **Update `preprocess.py`**: Integrate Imputer -> FeatureSelector -> Normalizer pipeline.
7.  **Verify**: Run `analyze_data.py` on new data to confirm 0 missing frames.

## 4. Expected Outcome
-   **Robustness**: No missing frames, invariant to position/zoom.
-   **Efficiency**: Smaller input size (~200-300 features) = Faster training.
-   **Stability**: Normalized data should stabilize the training loss.
