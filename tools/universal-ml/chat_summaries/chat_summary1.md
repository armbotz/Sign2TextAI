# Session Summary: SignCLIP Pretraining & Optimization

**Date**: December 13, 2024
**Current State**: SignCLIP Pretraining Completed (Winner Found)
**Next Goal**: Train Seq2Seq Decoder using Pretrained Encoder.

## 1. Environment & Context
*   **Active Directory**: `G:\PythonProjects\_for_classes\Sign2TextAI`
*   **Virtual Env**: `(.venv)` (Base)
*   **Primary Command**: 
    ```powershell
    python tools/universal-ml/src/run_sweep.py --config tools/universal-ml/config/[config_name].yaml
    ```
*   **TensorBoard**:
    ```powershell
    tensorboard --logdir tools/universal-ml/reports/runs
    ```

## 2. Achievements & Architecture
We successfully implemented and optimized the **SignCLIP** architecture to pretrain the Conformer Encoder.

### Architecture (`src/models/clip.py`)
*   **Video Encoder**: `ConformerModel` (Batch First, optimized).
*   **Text Encoder**: `DistilBERT` (Frozen).
*   **Projection Head**: `MLP` (Linear -> ReLU -> Linear) mapping both to 512-dim shared space.
*   **Loss**: InfoNCE (Contrastive Loss) with learnable Temperature.

### Key Optimizations
1.  **Data Augmentation** (`src/data/asl.py`):
    *   **Gaussian Noise**: `sigma=0.01` (Crucial for preventing memorization of exact coordinates).
    *   **Time Scaling**: `scale=0.15` (Stretches/Squeezes sequence length).
    *   *Bug Fix*: Added a secondary CTC validity check after augmentation to prevent crashes.

2.  **Flash Attention** (`src/models/architectures/conformer.py`):
    *   Refactored Conformer to use `batch_first=True` internally.
    *   Enables PyTorch 2.0+ SDPA (Flash Attention) automatically.

3.  **IO & Training Speed** (`src/data/asl.py`):
    *   **Problem**: "Lag" between epochs and GPU starvation.
    *   **Fix 1**: **Len Caching**. `__len__` now calculates once and caches, eliminating massive disk I/O on progress bar creation.
    *   **Fix 2**: **Persistent Workers**. `data.persistent_workers=True`. Keeps workers alive, preventing RAM cycling and respawn overhead.
    *   **Fix 3**: **Prefetch Factor**. `data.prefetch_factor=4`. Fills RAM with processed batches to smooth IO spikes.

## 3. The Winner: `signclip_E_reg`
From the overnight sweep (`clip_sweep_aug.yaml`), the best performing model was **Experiment E**.

**Configuration**:
*   **Name**: `signclip_E_reg` (Run ID likely `2_signclip_E_reg` or similar).
*   **Layers**: 4
*   **Hidden Dim**: 256
*   **Regularization**:
    *   Dropout: `0.3` (Heavy)
    *   Weight Decay: `0.05`
*   **Augmentation**: Enabled (Noise 0.01, Scale 0.15).

## 4. Next Steps: Decoder Training
**Goal**: Attach a Transformer Decoder to the pretrained `signclip_E_reg` encoder and train for Translation.

### Plan
1.  **New Config**: Create `decoder_finetune.yaml`.
2.  **Loading Logic**:
    *   Implement partial loading in `PyTorchAdapter` or `BaseModelAdapter`.
    *   Allow specifying `load_from: "signclip_E_reg"` (or path).
    *   **Crucial**: Extract *only* the `video_encoder` (Conformer). Discard `text_encoder` (DistilBERT) and `video_proj` (MLP Head).
3.  **Freezing Strategy**:
    *   **Step 1**: Freeze Encoder, Train ONLY Decoder for `N` epochs.
    *   **Step 2**: Unfreeze Encoder, Finetune entire model (possibly with lower LR).
    *   Config needs `encoder_freeze_epochs: 5` (example).

### Implementation Snippet Ideas
*   **Loading**:
    ```python
    # Pseudo-code for loading
    checkpoint = torch.load("path/to/signclip_E_reg/best_model.ckpt")
    state_dict = checkpoint['state_dict']
    # Filter for 'video_encoder.' prefix and remove it to match Conformer keys for Seq2Seq
    conformer_weights = {k.replace('video_encoder.', ''): v for k, v in state_dict.items() if 'video_encoder.' in k}
    self.encoder.load_state_dict(conformer_weights)
    ```
