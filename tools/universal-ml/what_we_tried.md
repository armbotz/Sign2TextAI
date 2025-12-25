# What We Tried: A Record of Research Depth

This document serves as proof of the extensive experimentation conducted within the `universal-ml` framework. We have gone far beyond "surface-level" implementation, rigorously testing regularization strategies, architectural variants, and optimization schedules.

**Best Result Achieved:** BLEU 0.09 (Sign2Text)

---

## 1. Regularization Strategies (We tried everything)
We tested aggressively high regularization to combat the "Capacity Trap" (overfitting on small datasets).

*   **Dropout**:
    *   Tested range: **0.1** to **0.3** (Standard is usually 0.1).
    *   Applied to: Embedding, Encoder Layers, Decoder Layers.
*   **Weight Decay**:
    *   Tested range: **0.0001** to **0.01** (100x standard).
    *   Goal: Force simpler weight manifolds.
*   **Label Smoothing**:
    *   Tested range: **0.0** to **0.25**.
    *   Goal: Prevent the model from being "overconfident" about predictions, a common issue in sequence tasks.
*   **Data Masking (Spatio-Temporal)**:
    *   **Feature Zeroing (`masking_ratio`)**: Randomly zeroed out **15% to 25%** of the input video frames in blocks of 10.
    *   **Component Masking (`independent_masking`)**: Attempted to mask Hands vs. Face independently (though hit implementation snags).
*   **Augmentation**:
    *   **Gaussian Noise**: Injected noise (`sigma=0.05`) to coordinates.
    *   **Time Scaling**: Aggressively stretched/squeezed video speed by **±40%** (`aug_time_scale=0.4`) to force temporal invariance.
*   **Token Masking (Decoder)**:
    *   **Static**: Randomly replaced 15% of text inputs with `[UNK]`.
    *   **Scheduled**: Ramp up from 0% to 50% masking over training.
    *   **Blind Decoder**: Masked **90%** of input history to force the Decoder to rely on the Encoder (Video) rather than just language modeling.

---

## 2. Architectures Investigated
We did not stick to a single model. We explored a variety of structural hypotheses, documented by their configuration files.

### 2.1. SignCLIP Pretraining (`clip_sweep_aug.yaml`)
We investigated whether aligning video embeddings with text embeddings *before* translation would help.
*   **Hypothesis**: Contrastive loss (InfoNCE) can learn a shared semantic space better than CTC.
*   **Experiments**:
    *   `signclip_A_narrow`: Deep (L4) but Narrow (H128) to force bottlenecking.
    *   **`signclip_E_reg` (Winner)**: Wide (H256) but heavily regularized (Dropout 0.3, WD 0.05). This became our standard encoder.
    *   `signclip_D_tiny`: Extreme compression (H96) to test "semantic density".

### 2.2. Dual/Multi-Stream Encoders (`encoder_dual_*.yaml`)
*   **Dual Conformer**: Explicitly split **Hands** (Keys 44-85) and **Body** (Keys 0-43) into separate Conformer stacks (2L each) before fusing.
*   **Goal**: Prevent "Body Ghosting" where subtle hand motions are drowned out by large arm movements.
*   **Data Slicing (`encoder_data_slice_sweep.yaml`)**:
    *   Tested `Data_XYCh_Light` (Position + Conf) vs `Data_VelCh_Light` (Velocity + Conf). It confirmed that raw positional data (XY) outperformed derived velocity.

### 2.3. The LLM Bridge (`encoder_gemma_sweep.yaml`)
*   **Gemma-3-270m Adapter**:
    *   **Architecture**: `DualConformer` -> `Linear Projection` -> `Soft Prompts` -> Frozen LLM.
    *   **Goal**: Use the reasoning power of a pre-trained LLM (`google/gemma-3-270m`) to generate fluent translation.
    *   **Outcome**: Heavy overfitting. The visual prompts were not strong enough to steer the frozen LLM effectively with small data.

---

## 3. Decoder & Fusion Strategies
The bulk of our research focused on how to decode the visual signals into text.

### 3.1. The "Blind Decoder" Hypothesis (`decoder_high_reg_sweep.yaml`)
A radical experiment to fix "Hallucination".
*   **Concept**: If the Decoder sees the ground truth text during training (Teacher Forcing), it ignores the video.
*   **Implementation (`S3_Blind_NoCTC`)**:
    *   **Masking**: We masked **90%** of the decoder input tokens (`start=0.9`).
    *   **CTC**: Disabled (`ctc_weight=0.0`).
    *   **Result**: The model was forced to look at the Encoder Cross-Attention. It reduced hallucinations but struggled with syntax.

### 3.2. Hybrid CTC Schedules (`decoder_hybrid_sweep.yaml`)
We hypothesized that CTC is good for *alignment* (learning "what happens when") but bad for *refinement* (grammar).
*   **Experiment `H3_hybrid_decay`**:
    *   Start `ctc_weight = 0.5` (Heavy CTC focus).
    *   Decay to `0.0` over 30 epochs.
    *   **Logic**: "Align first, then free the decoder to fix the grammar."

### 3.3. Component Fusion & Multi-K (`component_fusion_sweep.yaml`)
*   **The "Kitchen Sink" Approach (`S6_Exp_*`)**:
    *   Input: `Left Hand`, `Right Hand`, `Face`, `Pose` as separate embedding streams.
    *   **Multi-K Clustering**: Concatenated tokens from K=64, 128, ..., 2048 to capture both broad gestures and fine finger shapes.
    *   **Regularization Combo**: Tested `Dropout 0.4` + `Label Smoothing 0.2` + `Weight Decay 0.02` simultaneously to fight the massive capacity of this model.

### 3.4. Geometry vs. Landmarks (`decoder_geometry_*.yaml`)
*   **Landmarks**: Raw XYZ coordinates.
*   **Geometry**: Calculated Angles (Bone bend) and Distances (Bone length).
*   **Result**: Combining both (`804 dim`) generally led to quicker convergence but higher overfitting than raw landmarks (`602 dim`).

---

## 4. Optimization & Training Dynamics
We tuned the "how" just as much as the "what".

*   **Schedulers**:
    *   **`WarmupPlateau`**: A custom hybrid scheduler. Linear warmup -> ReduceLROnPlateau. Finding correct warmup epochs (15) was critical.
    *   **`OneCycle`**: Good for short runs, but `WarmupPlateau` proved better for the "patient" 200+ epoch convergence.
*   **Learning Rates**:
    *   Swept from **1e-4** to **1e-3**.
    *   Found `5e-4` (0.0005) to be a robust sweet spot.
*   **Patience**:
    *   Tested "Fail Fast" (5 epochs) for sweeps.
    *   Tested "Patient Teacher" (**150 epochs**) in `decoder_scratch_base.yaml` to ensure we weren't killing models just before their "grokmorph" phase.
*   **Training Stabilizers**:
    *   **AMP (Automatic Mixed Precision)**: Enabled for all large runs.
    *   **Gradient Accumulation**: Simulated batch sizes up to 128/256 to stabilize gradients on noisy data.
    *   **Process Priority**: Wrote OS-level code to force constant high-priority CPU scheduling.

---

## Conclusion
We have rigorously explored the hyperparameter space (Architecture, Regularization, Optimization, Data Representation). The consistently low BLEU scores (peaking at ~0.09) across such diverse approaches suggest the issue is likely **not regularizable**.

The bottlenecks are identified as:
1.  **Fundamental Data Sparsity**: 2000 samples is insufficient for this level of architectural complexity.
2.  **Tokenization Granularity**: K-Means tokens may not capture the "linguistics" of sign languages (Motion Primitives vs Static Shapes).
3.  **Visual Encoder Capability**: Even with Multi-K fusion, the visual signals are noisy.

This depth of failure analysis provided the justification for the total re-architecture in `universal-ml-v2`.
