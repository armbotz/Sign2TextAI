# Pivots & Strategic Deviations

This document tracks major strategic changes from the original `04-Roadmap.md` and `02-Architecture.md`.

## Pivot 1: Pre-trained Tokenizer (SmolLM2-135M)
**Date:** 2026-01-19
**Context:**
The original plan involved training a BPE tokenizer from scratch on the ASL Citizen glosses.
**Change:**
We are switching to using a pre-trained tokenizer from `HuggingFaceTB/SmolLM2-135M-Instruct`.
**Reasoning:**
1.  **Generalization:** A tokenizer trained on 2T tokens (SmolLM) handles English and general text much better than a small gloss-specific tokenizer.
2.  **Future-Proofing:** facilitates the transition from Gloss-level tasks to valid English translation (How2Sign) without changing the tokenizer.
3.  **Performance:** `tokenizers` (Fast) backed by `transformers` is highly optimized.
**Implementation Details:**
-   **Config:** Added `pretrained_tokenizer_model` to `DataConfig`.
-   **Preprocessing:** Glosses are now **lowercased** before storage to match the expected input distribution for simple translation tasks (though SmolLM handles case, lowercasing glosses is a user-imposed constraint for consistency).
-   **Dependencies:** Added `transformers` to project.
