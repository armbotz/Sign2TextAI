# Implementation Plan - Phase 6: Batch Experiments & Optimization

## 1. Batch Testing (Sweeps)

**Goal**: Allow users to define multiple experiments in a single config file to test different architectures and hyperparameters sequentially.

### Design
-   **New Entry Point**: `src/sweep.py`
-   **Config Structure**:
    ```yaml
    # sweep_config.yaml
    sweep:
      name: "architecture_search"
      base_config: "config/asl_debug.yaml"  # Optional base
      
      # List of experiments to run
      experiments:
        - name: "tcn_baseline"
          overrides: 
            - "model.type=tcn"
            - "model.hidden_dim=256"
            
        - name: "lstm_baseline"
          overrides:
            - "model.type=lstm"
            - "model.hidden_dim=256"
            
        - name: "tcn_large"
          overrides:
            - "model.type=tcn"
            - "model.hidden_dim=512"
            - "training.lr=0.0005"
    ```

### Components
1.  **`SweepRunner`**:
    -   Parses the sweep config.
    -   Iterates through `experiments`.
    -   Merges `base_config` with `overrides`.
    -   Instantiates `Engine` for each experiment.
    -   Runs training.
    -   Collects metrics.
2.  **Consolidated Report**:
    -   After all runs, generates a `sweep_report.html`.
    -   Table comparing all runs (Name, Best Val Loss, Training Time, etc.).

## 2. Performance Optimization (CPU Bottleneck)

**Goal**: Ensure the data pipeline can keep up with high-end GPUs (e.g., A100).

### Strategies
1.  **Automatic Mixed Precision (AMP)**:
    -   Use `torch.cuda.amp.GradScaler` and `autocast`.
    -   Reduces memory bandwidth and tensor core usage.
    -   **Action**: Update `PyTorchAdapter.train_step`.

2.  **DataLoader Optimization**:
    -   **`persistent_workers=True`**: Keeps workers alive between epochs.
    -   **`prefetch_factor`**: Increase to 2 or 4 to buffer batches.
    -   **Action**: Update `ASLDataProvider` config defaults.

3.  **Memory Pinning**:
    -   Already enabled (`pin_memory=True`), but verify usage.

## 3. Execution Plan
1.  Implement `src/sweep.py`.
2.  Update `PyTorchAdapter` to support AMP.
3.  Update `ASLDataProvider` with optimized defaults.
4.  Verify with a mini-sweep.
