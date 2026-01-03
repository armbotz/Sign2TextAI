# API Reference

This is a high-level reference for the Core components and Configuration Schema.

## 1. Configuration Schema (`config.yaml`)

The global configuration drives the entire pipeline.

### `task`
*   `type` (str): Defines high-level logic (e.g., "sequence_translation").
*   `input_mapping` (dict): Maps Task keys (e.g., `x`) to Dataset columns.
*   `loss_params` (dict): Hyperparams for loss functions (e.g., `label_smoothing`).

### `data`
*   `root_dir` (str): Base path for data shards.
*   `max_effective_batch` (int): Target batch size for gradient accumulation.
*   `max_physical_batch` (int): VRAM cap for batch size.
*   `max_vram_tokens` (int): Dynamic token-based limit (Auto-tuned).

### `model`
*   `type` (str): "graph", "sequential", or registered model name.
*   `layers` (list): For graph/sequential models. Defines topology.

### `training`
*   `mixed_precision` (str): "fp16", "bf16", or "no".
*   `compile_backend` (str): "auto", "eager", "inductor".

## 2. Core Class Reference

### `src.engine.task_adapter.TaskAdapter`
The translator between generic DataLoaders and specific Models.
*   `prepare_inputs(batch) -> Dict`: Extracts relevant keys based on config.
*   `compute_loss(outputs, batch) -> Tensor`: Computes task-specific loss.
*   `decode(outputs) -> Any`: Converts tensors to human-readable format.

### `src.modeling.meta_arch.GraphMetaModel`
The DAG (Directed Acyclic Graph) executor.
*   `forward(inputs)`: Topological sort execution of layers.
*   **State Dictionary**: Keys are layer names. Values are outputs.

### `src.data.loader.HybridBucketSampler`
Smart Batching.
*   **Logic**: Buckets sequences by length. Packs batches up to `max_vram_tokens`.
*   **Behavior**: Ensures minimal padding overhead while maintaining randomness.

### `src.engine.runners.deep_learning.DeepLearningRunner`
The Training Loop.
*   `fit()`: Main entry point.
*   `calibrate_batch_size()`: Binary search for max batch size.
*   `_run_batch_safe()`: Helper with OOM catch-and-retry logic.

### `src.core.registry.Registry`
Component Store.
*   `register(name=None)`: Decorator to add class to registry.
*   `build(name, **kwargs)`: Factory method.
