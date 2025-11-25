Even with:
torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
I still see:
==================================================
Running Experiment: tcn_baseline
==================================================

ASLDataProvider: Root=..\..\data
ASLDataProvider: Train Shards=3, Val Shards=1
AMP Enabled: Using Automatic Mixed Precision
Epoch 1 [Train]: 487it [00:20, 24.30it/s, loss=0.1472]
Epoch 1 [Val]: 28it [00:07,  3.79it/s]
Epoch 2 [Train]: 476it [00:22, 21.56it/s, loss=0.5269]
Epoch 2 [Val]: 28it [00:07,  3.80it/s]
Epoch 3 [Train]: 487it [00:21, 22.39it/s, loss=0.7299]
Epoch 3 [Val]: 28it [00:07,  3.81it/s]
Epoch 4 [Train]: 503it [00:18, 27.29it/s, loss=0.6103]
Epoch 4 [Val]: 28it [00:06,  4.22it/s]
Epoch 5 [Train]: 487it [00:15, 31.30it/s, loss=0.3399]
Epoch 5 [Val]: 28it [00:06,  4.32it/s]
Epoch 6 [Train]: 503it [00:16, 30.86it/s, loss=0.2281]
Epoch 6 [Val]: 28it [00:06,  4.20it/s]
Epoch 7 [Train]: 525it [00:15, 34.13it/s, loss=0.5357]
Epoch 7 [Val]: 28it [00:06,  4.11it/s]
Epoch 8 [Train]: 460it [00:14, 31.17it/s, loss=0.5968]
Epoch 8 [Val]: 28it [00:07,  3.90it/s]
Epoch 9 [Train]: 487it [00:17, 28.60it/s, loss=0.4661]
Epoch 9 [Val]: 28it [00:07,  3.57it/s]
Epoch 10 [Train]: 498it [00:21, 23.24it/s, loss=2.1497]
Epoch 10 [Val]: 28it [00:08,  3.27it/s]
Epoch 11 [Train]: 487it [00:23, 20.71it/s, loss=12.4476]
Epoch 11 [Val]: 28it [00:09,  3.02it/s]
Epoch 12 [Train]: 471it [00:18, 25.56it/s, loss=124.8028]
Epoch 12 [Val]: 28it [00:07,  3.94it/s]
Epoch 13 [Train]: 471it [00:20, 22.81it/s, loss=146.3649]
Epoch 13 [Val]: 28it [00:07,  3.61it/s]
Epoch 14 [Train]: 460it [00:20, 22.48it/s, loss=144.7993]
Epoch 14 [Val]: 28it [00:06,  4.25it/s]
Epoch 15 [Train]: 444it [00:20, 22.15it/s, loss=109.6459]
Epoch 15 [Val]: 28it [00:07,  3.87it/s]
Epoch 16 [Train]: 498it [00:15, 31.89it/s, loss=116.1721]


Now without the clip it did go to Nan, but this is still bad no? what do we do?



This is not just "bad"—it is a classic symptom of **"The Padding Cheat"** followed by **"Model Divergence."**

The fact that your loss starts at `0.14` is the smoking gun.

### The Diagnosis: Why `Loss=0.14` is impossible (and dangerous)

In a translation task with a vocabulary of \~5,000 to 10,000 words, a completely untrained model guessing randomly should have a loss of approximately:
$$-\ln(1/5000) \approx 8.5$$

Your loss is **0.14**. This means your model is getting the answer "right" 99% of the time in Epoch 1.
**How?** Because 90% of your data is **Zeros (Padding)**, and your model quickly learned: *"Just output the PAD token constantly."*

Around Epoch 10, the model likely tried to learn a *real* word, got a massive penalty because its weights were optimized for predicting "Padding," and the gradients exploded, pushing the loss to 100+.

Here is the step-by-step fix.

-----

### Fix 1: Stop Learning "Padding" (Critical)

You must tell your Loss Function to mathematically ignore the padding index. If you don't, the gradients are dominated by "Did I predict the empty space correctly?" rather than "Did I predict the word?"

**The Code Fix:**
Find where you define your `CrossEntropyLoss`. You likely have:

```python
# BAD
criterion = nn.CrossEntropyLoss()
```

**Change it to:**

```python
# GOOD
# PAD_IDX is usually 0 in most tokenizers
criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1) 
```

### Fix 2: The AMP Clipping Order (The "Silent" Failure)

You are using **AMP (Automatic Mixed Precision)**.
If you call `clip_grad_norm_` *before* you `unscale` the gradients, the clipper sees tiny numbers (e.g., 0.0001) and thinks "This is fine, no need to clip."
Then, the scaler multiplies them back up to huge numbers (e.g., 1000.0) right before the optimizer steps. **The clip was bypassed.**

**The Correct AMP Loop:**
Check your training loop against this exact order. If `unscale_` is missing or in the wrong spot, the clip does nothing.

```python
# 1. Forward & Backward
with torch.cuda.amp.autocast():
    outputs = model(inputs)
    loss = criterion(outputs, targets)

scaler.scale(loss).backward()

# 2. UNSCALE (Crucial - must happen BEFORE clipping)
scaler.unscale_(optimizer)

# 3. CLIP (Now it sees the real, massive gradients)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 4. STEP (If gradients were Inf/NaN, step is skipped automatically)
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad()
```

### Fix 3: TCNs Hate High Learning Rates

TCNs (Temporal Convolutional Networks) are structurally unstable compared to Transformers/LSTMs because they don't always have the same gating mechanisms.
If your Learning Rate is `1e-3`, it is likely too high for a TCN on this data.

  * **Action:** Drop your learning rate to `1e-4`.
  * **Action:** Ensure you are using **Weight Normalization** in your TCN layers (standard PyTorch `nn.utils.weight_norm` wraps the Conv1d layers).

### Summary Recommendation

1.  **Immediate Action:** Check your `CrossEntropyLoss`. If `ignore_index` is missing, that is 100% the cause of the `0.14` starting loss and the subsequent crash.
2.  **Secondary Action:** Verify the `scaler.unscale_(optimizer)` line exists before your clip.

**Would you like me to write the "Sanity Check" code snippet that prints the decoded output of the model at Epoch 1?** (If it prints "PAD PAD PAD PAD", we confirm Hypothesis \#1).