# Universal ML v2 Architecture

## 1. High-Level Overview

This framework is built on three core pillars:
1.  **Strict Configuration**: Everything is defined in YAML. The code adapts to the config, not the other way around.
2.  **The Artifact Store**: Every run is a self-contained product. It includes code versions, configs, logs, and checkpoints needed to reproduce it anywhere.
3.  **Component Registry**: A decentralized way to build models. New layers are added via `@register` without modifying a central list.

## 2. The Core Components

### A. The Registry (`src/core/registry.py`)
The registry is a dictionary mapping string names (e.g., `"stgcn_block"`) to Class Constructors.
- **Usage**: Decorate your class with `@register("my_component_name")`.
- **Effect**: The `Builder` can now instantiate this class by name from the YAML config.

### B. The Builder (`src/modeling/builder.py`)
Responsible for constructing the Model DAG (Directed Acyclic Graph) from a list of layer definitions.
- **Dry Run Initialization**: Solves the "Input Dimension" problem. The builder runs a dummy tensor through each layer as it instantiates it. This allows it to automatically determine `input_dim` for subsequent layers, saving you from manually calculating shapes.

### C. The Task Adapter (`src/engine/task_adapter.py`)
Decouples the generic Training Loop from specific Datasets.
- **Input Mapping**: Maps specific dataset keys (e.g., `"keypoints"`, `"prices"`) to generic model inputs (`x`).
- **Loss Computation**: Encapsulates specific loss logic (e.g., `CTE + CrossEntropy`) so the Trainer doesn't need to know about it.

## 3. Data Flow

```mermaid
graph LR
    Disk(Parquet Shards) --> RAM(Dataset & Augmentation)
    RAM --> Batch(PadCollate)
    Batch --> GPU(Model Forward)
    GPU --> Loss(TaskAdapter)
    Loss --> Backward(Optimizer)
```

## 4. Hardware Constraints
- **RAM**: ~32GB Limit. Large datasets use `mmap` (Memory Mapping). Streaming scalers are used for preprocessing.
- **VRAM**: 12GB Limit. Auto-tuning batch sizes and Mixed Precision (AMP) are enforced.
- **CPU**: 4-6 Workers. Pre-fetching enabled.
