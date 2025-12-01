# Model Architectures

This directory contains the various neural network architectures implemented for the ASL Finger Spelling recognition task.

## 1. LSTM (Long Short-Term Memory)
**File**: `lstm.py`
-   **Type**: Recurrent Neural Network (RNN)
-   **Rationale**: LSTMs are the standard baseline for sequence modeling. They effectively capture long-term dependencies in time-series data, making them well-suited for interpreting the continuous flow of sign language gestures.
-   **Pros**: Robust, well-understood, handles variable-length sequences naturally.
-   **Cons**: Can be slow to train due to sequential processing; prone to vanishing gradients in very deep networks.

## 2. GRU (Gated Recurrent Unit)
**File**: `gru.py`
-   **Type**: Recurrent Neural Network (RNN)
-   **Rationale**: GRUs are a simplified variant of LSTMs with fewer parameters. We test them to see if we can achieve similar accuracy to LSTMs but with faster training times and lower computational cost.
-   **Pros**: Faster training than LSTM, less memory usage.
-   **Cons**: May struggle with very complex, long-range dependencies compared to LSTMs.

## 3. TCN (Temporal Convolutional Network)
**File**: `tcn.py`
-   **Type**: Convolutional Neural Network (CNN)
-   **Rationale**: TCNs use 1D convolutions with dilations to capture temporal context. They offer a parallelizable alternative to RNNs. We test them to see if we can get better inference speed and stable gradients.
-   **Pros**: Highly parallelizable (fast training), stable gradients, flexible receptive field.
-   **Cons**: Fixed receptive field (unlike RNNs which theoretically have infinite history), memory intensive for deep stacks.

## 4. Transformer
**File**: `transformer.py`
-   **Type**: Attention-based
-   **Rationale**: Transformers have revolutionized NLP by using self-attention to weigh the importance of different time steps globally. We test this to see if "global attention" can better understand the context of a sentence than sequential RNNs.
-   **Pros**: Excellent at capturing global dependencies, highly parallelizable.
-   **Cons**: Quadratic memory complexity with sequence length (can be heavy for long videos), data-hungry (needs more data to generalize).

## 5. Conformer
**File**: `conformer.py`
-   **Type**: Hybrid (CNN + Transformer)
-   **Rationale**: Conformers combine the local feature extraction of CNNs with the global context of Transformers. They are currently State-of-the-Art (SOTA) in Speech Recognition. Since ASL is "visual speech," this architecture is a strong candidate for high performance.
-   **Pros**: Best of both worlds (Local + Global context), SOTA performance in similar domains.
-   **Cons**: Complex architecture, computationally expensive.
