# ASL Training Experiment Report

## Overview
This document summarizes the initial exploration into training an ASL-to-English translation model. The project aimed to develop a deep learning pipeline capable of converting sequence-based keypoint data into text.

## Approaches Explored

### 1. Baseline LSTM Model
- **Architecture**: A standard Recurrent Neural Network (RNN) using Long Short-Term Memory (LSTM) cells.
- **Goal**: Establish a baseline for sequence-to-sequence translation using CTC loss.
- **Status**: Implemented and functional.
- **Observations**: 
    - Training is inherently sequential, making it slower on long sequences.
    - susceptible to vanishing gradient problems over long temporal dependencies.

### 2. Temporal Convolutional Network (TCN)
- **Architecture**: A stack of dilated causal 1D convolutions.
- **Goal**: Improve training speed and capture long-range dependencies more effectively than LSTMs.
- **Status**: Implemented and integrated.
- **Observations**:
    - **Pros**: Significantly faster iteration times due to parallelization.
    - **Cons**: The model struggled to generalize in early tests. While it could successfully overfit a single batch (proving the architecture works), it often got stuck in local minima during larger runs.

## Key Findings & Limitations

### Training Duration
**Critical Context**: All models were trained for very short durations (< 1 hour). 
- Deep learning models, especially for sequence tasks, often require significantly longer training times (hours to days) to converge.
- The "failures" observed (high loss, poor generalization) may simply be a result of undertraining rather than fundamental architectural flaws.

### Codebase State
- The current codebase (`src/train.py`, `src/models/`, etc.) was developed rapidly to iterate on ideas.
- **Strengths**:
    - successfully implemented a functional PyTorch training loop.
    - Integrated TensorBoard logging.
    - Implemented custom metrics (CER, WER).
    - Created a hyperparameter sweep utility.
- **Weaknesses**:
    - The code became convoluted and tightly coupled, making debugging and extending difficult (e.g., the `train.py` duplication issue).
    - Lack of strict separation of concerns made it hard to swap components cleanly.

## Future Direction
We are pivoting from this specific codebase to a **Universal ML Framework**. 
- **Goal**: Create a highly optimized, modular, and data-agnostic training tool.
- **Scope**: Support for ASL (Seq2Seq), Intrusion Detection (Tabular/XGBoost), and Wildfire Detection (CNNs).
- **Key Features**:
    - Strict Separation of Concerns (Data, Model, Training, Reporting).
    - Robust Configuration Management.
    - Self-contained environment.
    - Advanced Reporting and Checkpointing (saving config with model).

## Conclusion
The initial ASL training phase served as a valuable prototype. It highlighted the need for a more rigorous software engineering approach to ML code. The lessons learned here (importance of modularity, need for robust logging, and better config management) will directly inform the design of the new Universal ML Framework.
