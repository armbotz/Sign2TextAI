# Problems Faced & Solutions Log

This document tracks the critical technical challenges encountered during the development of the ASL Translation Model, serving as a knowledge base for future debugging.

## 1. The "Zero Loss" Trap (CTC Validity)
**Symptom**: Training loss dropped to `0.0` immediately, but the model learned nothing.
**Cause**:
-   **CTC Requirement**: `Input_Frames >= 2 * Target_Tokens + 1`.
-   **Data Issue**: Many samples had `Frames < Tokens`.
-   **Result**: PyTorch's `CTCLoss` (with `zero_infinity=True`) silently zeroed out the loss for these impossible samples. The model was "perfect" because it was being asked to do nothing.
**Fix**:
-   Implemented strict data filtering in `ASLDataset`.
-   Dropped samples where `Frames < Tokens`.
-   Dropped "Long Outliers" (Frames > 11.7 * Words) and "Short Outliers" (Frames < 1.3 * Words).

## 2. The "Exploding Gradient" (NaN Loss)
**Symptom**: Loss suddenly spiked to `NaN` and training crashed.
**Cause**:
-   **BPE Tokenizer**: Switching from Character (Vocab 40) to BPE (Vocab 3000) increased the output layer size significantly.
-   **Learning Rate**: The original LR (`0.001`) was too high for the larger parameter space, causing gradients to explode.
**Fix**:
-   Lowered Learning Rate to `0.0001`.
-   Re-enabled `zero_infinity=True` as a safety net for rare "bad batches".

## 3. The "Lazy Local Minimum" (Padding Mask Bug)
**Symptom**: Model converged to ~5.0 loss and only predicted the first word (e.g., "So .", "And .").
**Cause**:
-   **Padding**: Batches contain videos of variable lengths, padded with Zeros.
-   **Attention**: The Transformer was attending to the *entire* sequence, including the padding zeros.
-   **Noise**: Since ~50% of the input was padding, the model was overwhelmed by noise and couldn't learn long-range dependencies.
**Fix**:
-   Passed `key_padding_mask` to `nn.MultiheadAttention` in `SqueezeFormer`.
-   This forced the model to ignore the padded regions.

## 4. The "Time Budget" Squeeze (Current)
**Symptom**: Model starts learning but regresses to short predictions or gives up on longer sentences.
**Cause**:
-   **Input FPS**: Data is 10 FPS.
-   **Architecture**: `SqueezeFormer` uses `Conv1d(stride=2)`, effectively downsampling to **5 FPS**.
-   **The Math**: A 5-second sentence (50 frames) becomes 25 frames. If it has 15 tokens, CTC needs ~31 frames.
-   **Result**: `25 < 31`. The model *physically cannot* fit the tokens into the time steps.
**Fix**:
-   **Disable Downsampling**: Remove the stride in `SqueezeFormer` to keep the full 10 FPS resolution.
-   **Robustness**: Updated `ASLDataset` to check `Frames / Stride < Tokens` to prevent future regressions if stride is re-enabled.

## 5. The "Safety Valley" (Anti-Blank Regularization)
**Symptom**: Model learns to predict "So ." or "And ." (mostly blanks) because it's safer than guessing wrong words.
**Cause**:
-   **Local Minimum**: The loss for predicting "Blank" is lower than predicting "Garbage".
-   **Confidence**: The model becomes 99% confident in predicting Blank.
**Fix**:
-   **Soft Penalty**: Added `anti_blank_weight` to the loss function.
-   **Logic**: `Loss += Weight * Mean(Prob_Blank)`.
-   **Effect**: Punishes the model for being *too confident* about blanks, forcing it to explore other tokens.

## 6. The "Identity Trap" (Pre-training Loss Dilution)
**Symptom**: Pre-training loss started suspiciously low (`~0.3`) and dropped rapidly to `0.01`, yet the model wasn't robust.
**Cause**:
-   **Unmasked Majority**: In MAE, we mask only ~15-40% of frames. The remaining 60-85% are effectively "Identity Mapping" (Input == Target).
-   **Loss Calculation**: We were averaging MSE over *all* frames.
-   **Result**: The model got a "free pass" on the unmasked frames, diluting the total loss. A loss of 0.01 actually meant "I perfectly copied the unmasked parts and failed the masked parts".
**Fix**:
-   **Mask Passing**: Updated `ASLDataset` to yield a boolean `mask` tensor.
-   **Masked Loss**: Updated `PyTorchAdapter` to calculate MSE **only** on the masked indices (`loss = ((out - target) * mask).sum() / count`).
-   **Effect**: Loss jumped to a realistic value, reflecting the true reconstruction error.

## 7. The "Fake" Model Switch (Critical)
**Issue:** The user attempted to sweep different architectures (`LSTM`, `Transformer`, `TCN`), but the `PyTorchAdapter` (`src/models/pytorch.py`) was hardcoded to always instantiate `ASLTranslator` (the TCN hybrid) regardless of the `model.type` config logic.
**Impact:** All previous experiments purporting to be "LSTM" or "Transformer" were actually just TCN runs. The results for those architectures are invalid.
**Detection:** Discovered during code review when inspecting `_init_model` in `pytorch.py`.
**Fix:** Refactored `_init_model` to explicitly check `config['model']['type']` and instantiate the correct class (`GRUModel`, `LSTMModel`, etc.) or fall back to `ASLTranslator` only if unspecified. Also audited other model files (`lstm.py`, etc.) to use config parameters correctly.

## 7. The "Fake" Model Switch (Critical)
**Issue:** I used batch size of 2 instead of higher, because I thought seeing the shared memory go up it meant it will drastically slow down the training process, but I was wrong, it slowed dow the itterations but sped up the training process, so.... yeah.
**Impact:** 5x speed up in the training process
**Detection:** Discovered when testing out OOM error handling, it was wierdly not giving OOM when I tried big batches, and I realized, it was both faster and no OOM... wierd
77: **Fix:** Increased batch size to 32.
78: 
79: ## 8. The "Gloss Gap" (CTC vs CLIP)
80: **Problem**: Our dataset has **Literal English** sentences (Search Phrases), not ASL Gloss.
81: **Impact**: CTC models failed to converge because the number of tokens (words) often exceeded the number of sign frames (ASL is concise), or the alignment was impossible (grammar mismatch).
82: **Fix**:
83: -   **Pivot to SignCLIP**: Instead of forcing token-by-token alignment, we use Contrastive Learning to align the *entire video vector* with the *entire sentence vector* (DistilBERT).
84: -   **Future**: Use this pretrained encoder for a Seq2Seq (Encoder-Decoder) model to handle translation without CTC constraints.
85: 
86: ## 9. The "Coordinate Memorization" (Overfitting 2.0)
87: **Symptom**: Model reached 99% accuracy on Training but 0% on Validation.
88: **Cause**: The model memorized the exact floating point coordinates of the training videos instead of learning "Sign Language".
89: **Fix**: implemented **On-the-Fly Data Augmentation** in `ASLDataset`:
90: -   **Gaussian Noise**: `sigma=0.01` (Tiny jitter).
91: -   **Time Scaling**: `scale=0.15` (Stretch/squeeze +/- 15%).
92: -   **Result**: Forces the model to learn robust motion patterns.
93: 
94: ## 10. The "Epoch Lag" (IO Storm)
95: **Symptom**: Massive GPU utilization drops (0%) and 10-20s pauses between epochs or Train/Val transitions.
96: **Cause**: `ASLDataset.__len__` was opening 20+ Parquet files *every time* a progress bar was created (Train start, Val start).
97: **Fix**:
98: -   **Caching**: Calculated length once in `__len__` and cached it.
99: -   **Persistent Workers**: Enabled `persistent_workers=True` to prevent worker respawn overhead.
100: -   **Manifest**: Added logic to read `total_samples` from `dataset_manifest.json` for 0-cost lookup.

## 11. The "Temporal Blurring" (FPS Bottleneck)
**Symptom**: Model convergence was slow and fragile. The previous best model ("S3 Geometry") took **32 epochs** to reach **0.03 BLEU**, and often plateaued.
**Cause**:
-   **Low Temporal Resolution**: At **10 FPS**, fast fingerspelling and subtle transitions were being "blurred" or lost between frames.
-   **Data Starvation**: The model had enough spatial data (coordinates) but lacked the *motion* density to distinguish similar signs.
**Discovery**:
-   User re-processed data at **24 FPS**.
-   **Result**: The same model reached **0.03 BLEU at Epoch 17** (nearly 2x faster) and continued to improve.
**Lesson**: For Sign Language, frame rate is not just "smoothness"—it is information content. 10 FPS is below the Nyquist rate for fast hand movements.

## 12. The "Argument Leak" (Strict Configs)
**Symptom**: `TypeError: ConformerModel.__init__() got an unexpected keyword argument 'components'`.
**Cause**:
-   **Config Passing**: We passed the entire `encoder_kwargs` (derived from `model` config) to the `ConformerModel` constructor.
-   **New Params**: We added `components` to the config for the Adapter, but the inner Model didn't know what to do with it and crashed.
**Fix**:
-   **Filtering**: Explicitly popped `components`, `token_embed_dim`, and `k_values` from `encoder_kwargs` in `PyTorchAdapter._init_model` before instantiation.

## 13. The "Dimension Collision" (Auto-Config vs. Manual)
**Symptom**: Model initialized with `input_dim=1147` (Feature Dim) instead of `input_dim=256` (Target Model Dim), leading to massive parameter explosion or mismatches.
**Cause**:
-   **Auto-Config**: `ASLDataset` automatically detects the feature dimension (1147 for Hands+Face+Pose+Geometry) and overrides `model.input_dim`.
-   **Component Fusion**: In Multi-K, `input_dim` means the *output* of the fusion projection, not the raw input.
**Fix**:
-   **Decoupling**: Renamed the embedding sizing param to `token_embed_dim`.
-   **Logic**: If `input_type='tokens'`, `PyTorchAdapter` ignores the auto-configured `input_dim` for embedding initialization and uses `token_embed_dim` (64) instead. The `input_dim` (256) is reserved for the Transformer backbone.

## 14. The "Scope Ghost" (NameError)
**Symptom**: `NameError: name 'vid_tokens' is not defined` in `ASLDataset`.
**Cause**:
-   **Refactoring**: Logic was moved into an `if is_tokenized:` block, but the variable `vid_tokens` was only defined in the loop *above* the block or assumed to be globally available from context, but was actually missing initialization inside the specific `isinstance` check branch.
**Fix**:
-   **Assignment**: Explicitly assigned `vid_tokens = video_tokens_list[i]` before usage.

## 15. The "Silent Array" (CUDA Assert)
**Symptom**: `RuntimeError: CUDA error: device-side assert triggered`.
**Cause**:
-   **Index Mismatch**: The DataLoader padding constant was `2048` (to support vocab sizes up to ~2000).
-   **Initialization**: The Component Embeddings were initialized based on K-values (e.g., K=64 -> Vocab=66).
-   **Crash**: When the model encountered a padding token `2048` in a stream that only expected `66`, it tried to access index 2048 in a tensor of size 66.
**Fix**:
-   **Standardization**: Enforced `GLOBAL_PAD_IDX = 2048` for *all* component embeddings, regardless of their individual K-values.

## 16. The "Type Blindness" (Validation Crash)
**Symptom**: `AttributeError: 'dict' object has no attribute 'numel'` (and later `dim`).
**Cause**:
-   **Legacy Assumptions**: The `val_step` code assumed `video_tokens` was always a `torch.Tensor`.
-   **New Reality**: With Component Fusion, `video_tokens` became a `dict` of tensors.
**Fix**:
-   **Type Checking**: Added explicit checks `if isinstance(video_tokens, dict): ...` to bypass legacy tensor-specific validations (`numel()`, `dim()`) that don't apply to dictionaries.

## 17. The "Masking Mismatch" (Feature vs. Token)
**Symptom**: `independent_masking=True` failed silently or behaved identically to global masking.
**Cause**:
-   **Hardcoded Shapes**: The masking logic expects a specific feature shape (602 dim) to identify body parts.
-   **New Data**: The new scaled geometry data has 1147 dimensions.
-   **Fallback**: The code caught the reshape error and fell back to global zeroing.
**Fix**:
-   **Architecture Decision**: Realized `masking_ratio` (Zeroing) is for *Continuous Features*, while `token_masking_prob` (Replacement) is for *Discrete Tokens*. For tokens, we rely on the latter.

## 18. The "Capacity Trap" (Overfitting)
**Symptom**: Large models (12 Layers, 768 Dim) overfitted immediately (Epoch 15).
**Cause**:
-   **Data Size**: The dataset is relatively small for such massive Transformer capacities.
-   **Regularization**: Default dropout/weight decay was insufficient for parameters > 50M.
**Fix**:
-   **Pivot**: Shifted sweep strategy to "Small & Diligent" (2-4 Layers, 128 Dim) with heavy regularization (Dropout 0.5, Smooth 0.25).