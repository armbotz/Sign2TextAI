# How to Add a New Module

The Universal ML v2 engine relies on a **Registry** system to instantiate classes from YAML configurations. This allows you to add custom layers, blocks, or models without modifying the core builder logic.

## Recently Added Modules
*   **TransformerBlock**: Standard Transformer Encoder (`transformer_block`).
*   **TemporalPositionalEncoding**: For ST-GCN `(N, C, V, T)` inputs (`temporal_positional_encoding`).
*   **PositionalEncoding**: Standard `(B, T, D)` PE (`positional_encoding`).
*   **MediaPipe86Graph**: Adjacency generator (`media_pipe86_graph`).

## 1. The Registry System

All model components live in `src/modeling/`. To make a class available to the YAML config, you must decorate it with `@register`.

```python
from src.core.registry import register
import torch.nn as nn

@register
class MyCustomBlock(nn.Module):
    def __init__(self, in_features, hidden_dim, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x, **kwargs):
        # x shape: (Batch, Seq, Feat)
        return {"out": self.block(x)}
```

## 2. The Interface Contract

Every registered module used in the `GraphMetaModel` must adhere to a strict I/O contract to ensure substitutability.

### Input
*   **`x`**: The primary input tensor.
*   **`**kwargs`**: Optional auxiliary inputs (e.g., `lengths`, `mask`, `encoder_out`).
    *   *Note:* Even if your layer doesn't use them, accept `**kwargs` to prevent runtime errors when the Graph executes.

### Output
*   **Return Type**: `Dict[str, torch.Tensor]`
*   **Keys**:
    *   `"out"`: The primary output tensor (passed to the next layer).
    *   `"aux_..."`: (Optional) Auxiliary outputs (e.g., `aux_ctc`, `attn_weights`). These are collected by the MetaModel and returned in the final output.

## 3. Registering Your Module

1.  **Create the File**: logical placement.
    *   Low-level ops -> `src/modeling/layers/common/`
    *   Composite blocks -> `src/modeling/layers/blocks/`
    *   Full models -> `src/modeling/models/`
2.  **Add `@register`**: As shown above.
3.  **Expose in `__init__.py`** (Crucial):
    *   The builder imports `src.modeling` recursively. Ensure your file is importable. If you create a new folder, add an `__init__.py`.

## 4. Using it in YAML

Once registered, you can reference it by its **snake_case** class name (or explicit name if provided to register).

```yaml
model:
  type: graph
  layers:
    - { name: "my_layer", type: "my_custom_block", in_features: 128, hidden_dim: 256 }
```

## 5. Resolving `input_dim: "auto"`

If your module performs a dimension change (e.g., Linear layer), the generic Builder needs to know how to initialize it when `input_dim="auto"`.

The Builder runs a **Dry Run**. It passes a dummy tensor of shape `(1, Known_Dim)` through your layer.
*   **Requirement**: Your layer must be instantiable and runnable with minimal arguments.
*   **Best Practice**: Use `lazy` initialization or standard PyTorch layers that infer shape if needed, OR ensure your `__init__` arguments match the YAML keys exactly.
