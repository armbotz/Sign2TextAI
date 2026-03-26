# ASL Pipeline Architecture Flaws & Implementation TODOs

Based on the rules and requirements outlined in [PRD_armrules.md](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/docs/PRD_armrules.md), here is a comprehensive review of the current architecture's flaws and the corresponding TODO list to fully implement the PRD.

## Architecture Flaws Identified

### 1. Keypoint Tracker Mismatch (Critical)
*   **PRD Requirement:** Ingest 3D landmark coordinates from **MediaPipe Holistic** (468 Face, 21 Hand x2, 33 Pose).
*   **Current Architecture:** The data processing pipeline in `tools/asl-data-processing/` is built for MediaPipe (reducing 543 points to 92). However, the real-time inference script ([webcam_pro_final.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/apps/backend/webcam_pro_final.py)) uses **RTMPose/RTMW**, which extracts 133 keypoints.
*   **Impact:** Models trained on the new MediaPipe data pipeline will immediately fail or perform poorly in the RTMW-based inference server due to dimension and feature mismatches.

### 2. Spatial Reference & Normalization (Constraint Violation)
*   **PRD Requirement:** Normalize scale based on the **distance between the user's shoulders**.
*   **Current Architecture:** [normalization.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/normalization.py) uses the 90th percentile of Torso Height (neck to mid-hip distance) for scaling.
*   **Impact:** Bounding box scale will fluctuate depending on how much of the user's torso is visible, failing the PRD requirement.

### 3. Missing Explicit NMM (Non-Manual Markers) Features
*   **PRD Requirement:** Face Mesh must detect **eyebrow furrowing** and **head rotation (yaw/shake)** to classify grammar (questions vs. negations).
*   **Current Architecture:** [geometry.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/geometry.py) only extracts vectors from the face centroid to 36 selected face points. It does not calculate head Euler angles (yaw, pitch, roll) or specific eyebrow bounding metrics.
*   **Impact:** The model relies purely on implicit learning for NMMs, which requires massive datasets. Explicit features are required by the PRD.

### 4. Limited Contact Point Detection
*   **PRD Requirement:** Detect when hand landmarks intersect with face/torso landmarks or the opposite hand.
*   **Current Architecture:** The `interactions` array in [geometry.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/geometry.py) only tracks the distance between the two wrists, and between each wrist and the face centroid.
*   **Impact:** Missing fingermark-to-body contact detection crucial for distinguishing signs like "Name" or "Fine".

### 5. Missing Dedicated Handshape Classifier
*   **PRD Requirement:** Neural network to categorize 21 hand landmarks into specific ASL handshapes (A, S, Y, R, etc.).
*   **Current Architecture:** Hand landmarks are passed transparently as raw (x,y) or bone vectors into the sequence model.
*   **Impact:** Fails PRD specification 3.4.

---

## TODO List for Implementation

### Phase 1: Reconstruct Data Processors (Data Pipeline Alignment)
- [ ] **Task 1.1:** Update [normalization.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/normalization.py) to scale using the distance between `l_shoulder` and `r_shoulder` instead of torso height.
- [ ] **Task 1.2:** Update [geometry.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/geometry.py) to explicitly calculate **head yaw, pitch, and roll** using MediaPipe's canonical face model points (Nose, Eyes, Ears).
- [ ] **Task 1.3:** Update [geometry.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/geometry.py) to calculate explicit **eyebrow furrow distances** (e.g., inner brow to inner brow distance, brow to eye distance).
- [ ] **Task 1.4:** Update [geometry.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/geometry.py) to add comprehensive **Contact Point Detection** (e.g., index fingertips distance to chest, thumb to chin).

### Phase 2: Inference Pipeline Overhaul (MediaPipe Integration)
- [ ] **Task 2.1:** Replace `rtmlib` with `mediapipe` Holistic in [webcam_pro_final.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/apps/backend/webcam_pro_final.py) to match the data ingestion PRD.
- [ ] **Task 2.2:** Re-implement the [FrameFeatureExtractor](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/kokos_model_code_checkpoint/webcam_pro_final.py#210-257) in the live inference loop to pass keypoints through the exact [SelectionProcessor](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/selection.py#5-66), [NormalizationProcessor](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/normalization.py#5-104), [KinematicsProcessor](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/kinematics.py#5-49), and [GeometryProcessor](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/geometry.py#6-193) classes used in training to ensure 1:1 mathematical parity.

### Phase 3: Dedicated Modeling
- [ ] **Task 3.1:** Create a **Handshape Classifier** module (small CNN/MLP) trained to classify static ASL alphabet handshapes from the 21 hand landmarks.
- [ ] **Task 3.2:** Wire the Handshape Classifier's output (either softmax probabilities or embedding) into the main temporal Sequence Model (LSTM/Transformer).
- [ ] **Task 3.3:** Ensure the sequence module supports LSTM as noted in the PRD (Currently uses [SignTransformer](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/kokos_model_code_checkpoint/webcam_pro_final.py#129-163), which is acceptable but an LSTM variant should be tested).
