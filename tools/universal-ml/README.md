# Universal ML Framework

A modular, configuration-driven Machine Learning framework designed for reproducibility and scalability.

## 📚 Documentation
*   **[Architecture & Config Reference](ARCHITECTURE.md)**: Detailed explanation of the system design and all configuration options.

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Create venv
python -m venv tools/universal-ml/.venv

# Install dependencies (Windows/CUDA 11.8)
tools/universal-ml/.venv/Scripts/pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
tools/universal-ml/.venv/Scripts/pip install -e tools/universal-ml
```

### 3. Run a Sweep (Recommended)
The most common way to train is using the sweep runner, which handles experiments defined in a config file.

**Seq2Seq Translation (Current Best Practice):**
```bash
python tools/universal-ml/src/run_sweep.py --config tools/universal-ml/config/decoder_hybrid_sweep.yaml
```

**SignCLIP Pretraining (Deprecated, but available):**
```bash
python tools/universal-ml/src/run_sweep.py --config tools/universal-ml/config/clip_sweep_aug.yaml
```

### 4. Monitor Training
```bash
tensorboard --logdir tools/universal-ml/reports/runs
```

---

## 🛠️ Manual Usage

You can also run individual training phases manually.

### Phase 1: Pre-training (MAE)
Learns to reconstruct masked frames (physics/kinematics).
```bash
python tools/universal-ml/src/main.py --config tools/universal-ml/config/asl_pretrain.yaml
```

### Phase 2: Fine-tuning (CTC)
Learns to translate ASL to text.
**Note**: Update `pretrained_checkpoint` in `asl_finetune.yaml` first!
```bash
python tools/universal-ml/src/main.py --config tools/universal-ml/config/asl_finetune.yaml
```

## 📂 Project Structure
```text
tools/universal-ml/
├── config/                # YAML Configs (Base + Experiments)
├── reports/               # Logs, Checkpoints, HTML Reports
├── src/                   # Source Code
│   ├── core/              # Engine & State Management
│   ├── data/              # Data Providers (ASL)
│   ├── models/            # Model Architectures (TCN, Transformer)
│   └── run_sweep.py       # Main Entry Point
└── ARCHITECTURE.md        # Deep Dive & Config Reference
```

## 💡 Key Features
*   **Resumable Training**: Automatically resumes from `last_model.ckpt` or `interrupted.ckpt`.
*   **Graceful Interrupts**: Press `Ctrl+C` once to pause at the end of a batch and choose to save/exit.
*   **Chunk Masking**: Prevents overfitting by masking contiguous blocks of frames.
*   **Early Stopping**: Automatically stops if validation loss plateaus.
*   **Automatic Mixed Precision (AMP)**: Faster training on modern GPUs.
*   **Graph Neural Networks**: Native support for ST-GCN on skeletal data.
*   **Dynamic Data**: Auto-configuration via `dataset_manifest.json`.
