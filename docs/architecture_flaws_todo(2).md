# ASL Pipeline — PRD Architecture Compliance TODO

> **Status**: All code changes complete. Awaiting data regeneration on training machine.

---

## ✅ Completed Tasks

### Phase 1: Data Processors (Fixed)
- [x] **Task 1.1** — [normalization.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/normalization.py): Shoulder-to-shoulder scaling (was torso height)
- [x] **Task 1.2** — [geometry.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/verify_geometry.py): Added explicit eyebrow furrow NMM distances  
- [x] **Task 1.3** — [geometry.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/verify_geometry.py): Added fingertip-to-face and fingertip-to-chest contact vectors
- [x] **Task 1.4** — [geometry.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/verify_geometry.py): Expanded from 3 interaction pairs → 11 (NMM + contacts)

### Phase 2: Inference Pipeline (Fixed)
- [x] **Task 2.1** — [webcam_mediapipe_inference.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/kokos_model_code_checkpoint/webcam_mediapipe_inference.py): Replaced RTMPose/rtmlib with MediaPipe Holistic
- [x] **Task 2.2** — [webcam_mediapipe_inference.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/kokos_model_code_checkpoint/webcam_mediapipe_inference.py): Inference now uses identical pipeline processors as training (Selection → Normalization → Kinematics → Geometry)

### Phase 3: Neural Network Blocks (Created)
- [x] **Task 3.1** — [blocks.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/universal-ml-v4/src/model/layers/blocks.py): Created [HandshapeClassifierBlock](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/universal-ml-v4/src/model/layers/blocks.py#1136-1174) (MLP for 21 hand landmarks → handshape embedding)
- [x] **Task 3.2** — [blocks.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/universal-ml-v4/src/model/layers/blocks.py): Created [LSTMSequenceBlock](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/universal-ml-v4/src/model/layers/blocks.py#1175-1214) (Bidirectional LSTM for temporal modeling)
- [x] **Task 3.3** — [asl_signnet_v19_prd_compliant.yaml](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/universal-ml-v4/config/asl_signnet_v19_prd_compliant.yaml): New training config using all PRD features

### Phase 4: Configs (Created)
- [x] **Task 4.1** — [preprocessing_train_v2.yaml](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/configs/preprocessing_train_v2.yaml): Train split config outputting to `processed_data_v2/`
- [x] **Task 4.2** — [preprocessing_val_v2.yaml](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/configs/preprocessing_val_v2.yaml): Val split config outputting to `processed_data_v2/`
- [x] **Task 4.3** — [asl_signnet_v19_prd_compliant.yaml](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/universal-ml-v4/config/asl_signnet_v19_prd_compliant.yaml): Full model training config

---

## 🔲 Remaining Tasks (On Training Machine)

### Step 1: Regenerate Training Data
Run these commands on the machine that has the How2Sign dataset and raw keypoints:

```bash
# Navigate to the data processing tool
cd tools/asl-data-processing

# Process TRAIN split (outputs to data/processed_data_v2/)
python -m src.main --config configs/preprocessing_train_v2.yaml

# Process VAL split
python -m src.main --config configs/preprocessing_val_v2.yaml
```

> **Important**: The v2 configs point to `G:/PythonProjects/_for_classes/Sign2TextAI/data/`. 
> Update `data_root` in the YAML if your data is elsewhere.

### Step 2: Convert to Arrow Format (if using universal-ml-v4)
If the training framework expects `.arrow` files instead of `.parquet` shards, run the conversion step your pipeline uses.

### Step 3: Train the Model
```bash
cd tools/universal-ml-v4
python -m src.core.runner --config config/asl_signnet_v19_prd_compliant.yaml
```

> **Note**: The first run will auto-detect the new feature dimension via ModelBuilder's dry-run system. 
> The `in_dim: "auto"` entries will resolve automatically.

### Step 4: Deploy to Inference
Once training completes, update the checkpoint path in [webcam_mediapipe_inference.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/kokos_model_code_checkpoint/webcam_mediapipe_inference.py):
```python
DEFAULT_CHECKPOINT = r"path/to/experiments/asl_signnet_v19_prd_compliant/best_model.pt"
```

Then run:
```bash
cd tools/kokos_model_code_checkpoint
python webcam_mediapipe_inference.py --checkpoint "path/to/best_model.pt"
```

---

## Files Modified/Created

| File | Action | Description |
|------|--------|-------------|
| [tools/asl-data-processing/src/processors/normalization.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/normalization.py) | Modified | Shoulder-to-shoulder scaling |
| [tools/asl-data-processing/src/processors/geometry.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/src/processors/geometry.py) | Modified | NMM + contact features (11 pairs) |
| [tools/asl-data-processing/configs/preprocessing_train_v2.yaml](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/configs/preprocessing_train_v2.yaml) | Created | v2 train preprocessing config |
| [tools/asl-data-processing/configs/preprocessing_val_v2.yaml](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/asl-data-processing/configs/preprocessing_val_v2.yaml) | Created | v2 val preprocessing config |
| [tools/kokos_model_code_checkpoint/webcam_mediapipe_inference.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/kokos_model_code_checkpoint/webcam_mediapipe_inference.py) | Created | MediaPipe-based inference script |
| [tools/universal-ml-v4/src/model/layers/blocks.py](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/universal-ml-v4/src/model/layers/blocks.py) | Modified | +HandshapeClassifierBlock, +LSTMSequenceBlock |
| [tools/universal-ml-v4/config/asl_signnet_v19_prd_compliant.yaml](file:///c:/Users/arman/Desktop/491MVPtesting/Sign2TextAI/tools/universal-ml-v4/config/asl_signnet_v19_prd_compliant.yaml) | Created | v19 training config |
