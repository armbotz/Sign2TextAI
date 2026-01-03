# Adding New Modules

This guide explains how to extend the framework with new Layers, Blocks, or Models.

## 1. The Hierarchy

*   **Atomic Layers** (`src/modeling/layers/atomic.py`): Simple wrappers around PyTorch primitives (Linear, Conv1d).
*   **Common Components** (`src/modeling/layers/common/`): Reusable logic (GraphConv, Attention).
*   **Blocks** (`src/modeling/layers/blocks/`): High-level units (STGCNBlock, ConformerBlock).
*   **Models** (`src/modeling/models/`): Full architectures (if not using MetaArch).

## 2. Step-by-Step: Adding a New Layer

### Step 1: Define the Class
Create a new file (e.g., `src/modeling/layers/my_layer.py`) or add to an existing one.

```python
import torch.nn as nn
from src.core.registry import register

@register("my_custom_layer")
class MyCustomLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x: (Batch, Channels, Time) or (Batch, Time, Channels) - Be consistent!
        return self.net(x)
```

### Step 2: Register specific inputs (Optional)
If your layer needs specific arguments from the Config that aren't standard, just add them to `__init__`. The `Builder` passes all extra config keys as kwargs.

### Step 3: Use in Config
Now you can use it immediately in your YAML:

```yaml
model:
  type: sequential
  layers:
    - { type: "my_custom_layer", output_dim: 128, dropout: 0.2 }
```

## 3. Adding a New Loss / Task

Modify or extend `src/engine/task_adapter.py`.
1.  Define a new Task Type string (e.g., `"stock_prediction"`).
2.  Implement the `compute_loss` logic for that type.
