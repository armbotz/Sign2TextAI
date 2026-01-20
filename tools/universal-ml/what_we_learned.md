# What We Learned: The capabilities of `universal-ml`

This document serves as a comprehensive logical explanation of the current `universal-ml` pipeline features, capabilities, and configurations. It is intended to guide the design of `universal-ml-v2`.

---

## 1. Top-Level Workflow
The pipeline is a **Config-Driven Training Engine**.
*   **Entry**: `run_sweep.py` reads a global configuration + experiment overrides.
*   **Flow**: `Config` -> `DataProvider` (Load/Prep) -> `ModelAdapter` (Initialize/Wrap) -> `Engine` (Train Loop).
*   **Sweeps**: Supports running sequential experiments with automatic ID generation and resumability.
*   **Stability**: On Windows, it automatically sets Process Priority to `HIGH` to prevent OS throttling.

---

## 2. Configuration Capabilities (`config/*.yaml`)
Everything is controllable via YAML.

### Training Configuration (`trainer` / `training`)
*   **`epochs`**: Number of training cycles.
*   **`patience`**: Early stopping patience (epochs without improvement).
*   **`accumulate_grad_batches`**: Gradient accumulation steps (Simulates larger batch size).
*   **`amp`**: Automatic Mixed Precision (True/False) for GPU acceleration.
*   **`grad_clip`**: Gradient Norm Clipping value.
*   **`limit_train_batches`**: Debug option to limit batches per epoch.
*   **`repeat_train_loader`**: Multiplier to repeat the data loader N times per "epoch" (Reduces I/O overhead of restarts).
*   **`overfit_batch`**: Debug mode to train on a single batch repeatedly.
*   **`resume_checkpoint_type`**: Which checkpoint to resume from (`last`, `best`, `interrupted`).
*   **`freeze_encoder_epochs`**: Number of epochs to keep the encoder frozen (Fine-tuning strategy).

### Data Configuration (`data`)
*   **`root`**: Path to dataset.
*   **`masking_ratio`**: **Global Zeroing**. Percentage of input frames to zero out (Encoder Regularization).
*   **`independent_masking`**: Attempts to mask body parts separately (Currently buggy/limited implementation).
*   **`max_frames`**: Filter out sequences longer than N frames.
*   **`whitelist`**: Path to JSON file for Curriculum Learning (Restrict training to specific subset of video IDs).
*   **`aug_noise_sigma`**: Standard deviation for Gaussian Noise injection.
*   **`aug_time_scale`**: factor for Random Time Scaling (Stretching/Squeezing video speed).
*   **`use_features`**: List of features to load from Manifest (e.g., `['landmarks', 'geometry']`).

### Model Configuration (`model`)
*   **`type`**: Architecture alias (`conformer`, `transformer`, `lstm`, `gru`, `seq2seq`, `clip`).
*   **`input_type`**: `continuous` (XYZ coords) or `tokens` (Discrete IDs).
*   **`input_dim`**: Input feature dimension (or fusion target dim).
*   **`hidden_dim`**: Model internal width.
*   **`num_layers`**: Encoder depth.
*   **`decoder_layers`**: Decoder depth (for Seq2Seq).
*   **`dropout`**: Dropout probability.
*   **`num_classes`**: Output vocabulary size (must match Tokenizer, e.g. 8000).

#### Component Fusion (V2) (`model.components`)
*   **`components`**: Dictionary defining body parts (hands, face, pose).
*   **`k_values`**: List of K-Means cluster sizes per component (e.g., `[64, 256]`).
*   **`token_embed_dim`**: Embedding size for each K-stream.
*   **`input_indices`**: Which landmarks map to which component.

---

## 3. Data Pipeline Logic (`src/data/asl.py`)

### 3.1. Loading Primitives
*   **Parquet Sharding**: Reads data from multiple `.parquet` files.
*   **Manifest Driven**: Relies on `dataset_manifest.json` for metadata (FPS, Dimensions, Feature Structure) to avoid scanning files.
*   **Caching**: Caches dataset length calculation (`__len__`) to prevent I/O storms.

### 3.2. Tokenization Support
*   **V2 Components**: Can load complex nested token dictionaries: `hands_left` (T, K), `face` (T, K).
*   **Jagged Handling**: Handles misaligned stream lengths by truncating to the minimum length across streams.
*   **Legacy**: Supports Single-K and Global Multi-K loading.

### 3.3. Augmentation (On-the-Fly)
*   **Jitter**: Adds random Gaussian noise to coordinates.
*   **Time Scaling**: Resamples the sequence to be faster or slower (Simulation of speed variance).
*   **Safety**: Re-verifies CTC constraints (`Frames >= 2*Tokens + 1`) after augmentation; drops sample if invalid.

### 3.4. Masking
*   **Encoder Masking (`masking_ratio`)**: Sets blocks of **10 continuous frames** to `0.0`. This is "Global Feature Dropout".
*   **Component Masking (`independent_masking`)**: Logic exists to mask Hands/Face independently, but currently relies on hardcoded dimensions (602) and fails (fallback to global) on 1147-dim data.

---

## 4. Training Engine Logic (`src/core/engine.py`)

### 4.1. The Loop
1.  **Chained Loader**: Uses `itertools.chain` to repeat the DataLoader multiple times per epoch (reduces worker startup cost).
2.  **Graceful Interrupt**: Catches `Ctrl+C`. Finishes the current batch, saves an `interrupted.ckpt`, and exits cleanly. Double `Ctrl+C` forces exit.
3.  **OOM Handling**: The Sweep Runner catches `OutOfMemoryError`, clears CUDA cache, and skips to the next experiment automatically.

### 4.2. Resumability
*   **Auto-Resume**: If a checkpoint exists in the `run_dir`, it automatically loads it.
*   **State Tracking**: Restores `epoch`, `global_step`, and `best_val_loss` to ensure continuity.
*   **Checkpoint Types**:
    *   `last_model.ckpt`: Saved every epoch (Safety).
    *   `best_model.ckpt`: Saved only when validation loss improves.
    *   `interrupted.ckpt`: Saved on manual stop.

### 4.3. Reporting
*   **HTML Report**: Generates a static HTML summary at the end of training.
*   **TensorBoard**:
    *   `runs/{name}`: Logs Batch-level metrics (Training Loss).
    *   `runs/{name}/epochs`: Logs Epoch-level metrics (Val Loss, WER, BLEU). Purges future steps on resume to prevent graph artifacts.

---

## 5. Model Architecture Capabilities (`src/models/*`)

### 5.1. Adapter Pattern (`pytorch.py`)
*   **Abstraction**: Wraps any PyTorch `nn.Module`.
*   **Device Agnostic**: Handles `.to(device)` for Tensors and Dictionaries recursively.
*   **Optimization**: Wraps `AdamW` and Schedulers (`OneCycle`, `Plateau`, `WarmupPlateau`).
*   **Freezing**: Can freeze the Encoder module for N epochs (Transfer Learning).

### 5.2. Seq2Seq + Conformer (`seq2seq.py`)
*   **Hybrid Architecture**: Conformer Encoder + Transformer Decoder.
*   **Hybrid Loss**:
    *   **Cross Entropy**: Decoder predicts next token.
    *   **CTC Auxiliary**: Encoder predicts tokens directly (optional `ctc_weight` > 0). Forces encoder alignment.
*   **Regularization**:
    *   **Token Masking (`token_masking_prob`)**: Replaces input text tokens with `[UNK]` or `[MASK]` to prevent Posterior Collapse.
    *   **Anti-Blank**: Penalizes high confidence in [PAD] tokens (CTC).
    *   **Label Smoothing**: Softens target distribution.
*   **Scheduled Sampling**:
    *   Can mix Ground Truth (Teacher Forcing) and Model Prediction during training.
    *   Decays from 1.0 (All Teacher) to 0.7 (Partial Student) over epochs.
*   **Inference**:
    *   **Greedy Search**: Fast.
    *   **Beam Search**: Slow but accurate (Width Configurable).

### 5.3. Parameter Scheduling (`scheduler.py`)
*   **Unified System**: Any float parameter (`lr`, `dropout`, `ctc_weight`, `token_masking_prob`) can be scheduled.
*   **Modes**: `linear`, `cosine`, `step`.
*   **Example**: Decay `ctc_weight` from 0.5 to 0.0 over 30 epochs.

### 5.4. SignCLIP (Contrastive Learning) (`models/clip.py`)
*   **Goal**: Align Video Encoders with Text Encoders *without* explicit translation (Zero-Shot potential).
*   **Structure**:
    *   **Video Encoder**: Standard `ConformerModel` -> Mean Pooling -> MLP Projection (512d).
    *   **Text Encoder**: Frozen `DistilBERT` -> [CLS] Token -> MLP Projection (512d).
*   **Loss**: Contrastive Loss (InfoNCE) with learnable Temperature (Logit Scale).
*   **Data Flow**: Aligns the *entire video* representation with the *sentence* representation.

### 5.5. Frozen LLM Adapter (`seq2seq_llm.py`)
*   **Goal**: Leverage reasoning power of Large Language Models (Gemma-3-270m) for translation.
*   **Structure**:
    *   **Visual Encoder**: `DualConformer` extracts features (B, T, 256).
    *   **Projector**: `Linear -> GELU -> Linear` maps 256d -> LLM Dim (e.g., 2048d).
    *   **Frozen LLM**: Takes `[Visual_Prompts, Text_Tokens]` as input.
*   **Training**: Trained via Causal Language Modeling (Next Token Prediction) on the text part only. The Visual Prompts act as a "Soft Prompt" prefix.
*   **Memory Efficiency**: Supports Gradient Checkpointing to fit LLMs on consumer GPUs.

### 5.6. Advanced Encoders
*   **Dual Stream Conformer (`dual_conformer.py`)**:
    *   **Explicit Splitting**: Hardcodes indices for Hands (44-85) and Body (0-43).
    *   **Independent Processing**: Two separate Conformer stacks process local (Hand) and global (Body) features.
    *   **Late Fusion**: Concatenates streams and passes through a final fusion encoder.
*   **Shift-GCN (`shift_gcn.py`)**:
    *   **Spatial Graphs**: Uses an adjacency matrix of the human skeleton (86 nodes).
    *   **Logic**: `Output = Input @ Adjacency.T`. Propagates information between connected joints.
    *   **Efficiency**: Replaces heavy 3D Conv with lightweight Graph Shifts + 1x1 Convs.

---

## 6. Tokenization V2 (`run_tokenization_v2.py`)
*   **Concept**: Decompose Body into `Hands`, `Face`, `Pose`.
*   **Normalization**: Root-centers hands relative to wrist before clustering.
*   **Multi-Scale**: Clusters each component at multiple resolutions (K=64, K=256, K=1024).
*   **Output**: Produces parallel streams of integers (Tokens) representing visual primitives.

---

## 7. Files Audited
The following files were read to compile this document:
*   `src/run_sweep.py`
*   `src/core/engine.py`
*   `src/core/state.py` (Indirectly via Engine)
*   `src/data/asl.py`
*   `src/models/base.py`
*   `src/models/pytorch.py`
*   `src/models/seq2seq.py`
*   `src/utils/scheduler.py`
*   `src/scripts/run_tokenization_v2.py`
*   `config/*.yaml` (References)
*   `src/utils/logging.py` (Indirectly)
