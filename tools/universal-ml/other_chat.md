This is a sophisticated codebase. It follows a clean "Clean Architecture" style separation of concerns (Engine vs. Provider vs. Adapter), uses modern PyTorch features (AMP, OneCycleLR), and includes a solid sweeping infrastructure.

However, there are **two critical "showstopper" bugs** that will prevent the code from running, and a few architectural risks.

### 1\. The Critical Crash: `len(IterableDataset)`

In `main.py`, line 84, you calculate `steps_per_epoch`:

```python
train_loader = data_provider.get_train_loader()
steps_per_epoch = len(train_loader)  # <--- CRASH
```

**The Problem:** Your `ASLDataset` inherits from `IterableDataset`. In PyTorch, a `DataLoader` wrapping an `IterableDataset` **does not have a length** (it raises a `TypeError` when you call `len()`).
**The Fix:** You must calculate the number of steps manually based on file metadata, or pass an arbitrary size if you are streaming infinite data.

**Recommended Fix in `asl.py`:**
Add a method to estimate the size or count rows in Parquet metadata without reading the files. Or, since you are reading shards, calculate:
`total_rows = sum(rows_in_shards) / batch_size`.

### 2\. The Dimension Mismatch (Shape Error)

**The Problem:**

  * In `asl.py` (Line 59), you hardcode the reshape:
    `kps = kps_flat.reshape(T, 172)`
  * In `pytorch.py` (Line 183), you default the model input:
    `input_dim = config.get('model', {}).get('input_dim', 1629)`

Unless your `config.yaml` explicitly sets `model.input_dim = 172`, your first linear layer will explode with:
`RuntimeError: mat1 and mat2 shapes cannot be multiplied (N x 172 and 1629 x Hidden)`

**The Fix:**
Dynamically determine `input_dim` in the DataProvider and pass it to the Model Adapter, or ensure the config matches the hardcoded data parsing exactly.

-----

### 3\. Data Loading & Multiprocessing Risks

In `asl.py`, the `__iter__` method logic for sharding is generally correct, but there is a race condition risk in `_resolve_data_root`.

  * **Zip Extraction:** If you run `main.py` with `num_workers > 0` in the dataloader, or run `sweep.py` (which likely launches multiple processes), multiple workers might try to unzip the file to the cache directory simultaneously.
  * **Fix:** Ensure the zip extraction happens in `__init__` (main process only) before the workers fork, or use a file lock.

### 4\. Code Soundness & Minor Issues

#### A. Metric Calculation (BLEU on Characters)

In `pytorch.py`:

```python
self.bleu = BLEUScore().to(device)
...
bleu_targets = [[t] for t in texts]
val_bleu = self.bleu(decoded_preds, bleu_targets)
```

Your `decoded_preds` are strings of characters (e.g., "hello world"). BLEU is designed for *word-level* n-grams. Using it on character streams often results in near-zero scores or meaningless metrics unless you tokenize the characters as "words" (e.g., "h e l l o").
**Recommendation:** Stick to WER (Word Error Rate) or CER (Character Error Rate). If you want semantic similarity, consider simple accuracy or Levenshtein distance.

#### B. Permutation Logic (Correct, but fragile)

Your flow is:

1.  **Data:** `(Batch, Time, Feats)` (from `collate_fn`)
2.  **Model (TCN/Conformer):** Expects `(Batch, Time, Feats)`, outputs `(Batch, Time, Classes)`.
3.  **Loss (CTC):** Expects `(Time, Batch, Classes)`.

In `pytorch.py`:

```python
logits = self.model(kps, lengths) # (B, T, C)
logits = logits.permute(1, 0, 2)  # (T, B, C) -> Correct for CTC
```

This is **correct**. However, `TransformerModel` in `transformer.py` usually expects `(Time, Batch)` by default in PyTorch, but you manually permute it at the start of `forward`. This is consistent, just be careful if you swap in standard PyTorch implementations later.

#### C. `ConformerBlock` Memory Leak Risk

In `conformer.py`:

```python
mask = torch.arange(max_len, device=x.device).expand(batch_size, max_len) >= lengths.unsqueeze(1)
```

This creates a new mask every forward pass. While not a leak per se, for very long sequences in a `for` loop, this is computationally wasteful.
**Optimization:** It's better to create the mask once per batch in the Adapter and pass it down, or use `nn.Transformer`'s built-in mask generation utilities.

### 5\. Summary of Recommended Fixes

Here is the corrected `main.py` snippet to handle the `len()` crash:

```python
# In main.py

# ... inside main() ...
    train_loader = data_provider.get_train_loader()
    
    # FIX: Handle IterableDataset length
    try:
        steps_per_epoch = len(train_loader)
    except TypeError:
        # If config doesn't specify, we need a heuristic or a hard limit
        if hasattr(data_provider, 'estimate_length'):
             steps_per_epoch = data_provider.estimate_length()
        else:
             # Fallback: estimate based on config size / batch_size
             steps_per_epoch = config['data']['size'] // config['data']['batch_size']
             logger.warning(f"Could not determine exact loader length. Estimating {steps_per_epoch} steps.")

    model_adapter = get_model_adapter(config, device, steps_per_epoch)
```

And in `asl.py`, remove the hardcoding:

```python
# In ASLDataset.__iter__
feature_len = 172 # TODO: Read this from Config!
kps = kps_flat.reshape(T, feature_len)
```

**Verdict:**
The code is **Conceptually Sound (8/10)** but **Operationally Broken (Run-time Error)**. The architecture handles complex tasks (sweeps, architecture switching, abstraction) very well, but the specific implementation of the Data Loading vs. Model config linkage needs immediate fixing.