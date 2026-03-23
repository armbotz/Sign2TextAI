# Documentation

### Universal ML v4: Cellular Architecture Strategy
## Vision
A fully modular, **Cellular** Machine Learning pipeline designed for high-performance training on consumer hardware. 

## The "Cellular" Philosophy (V4)
In V4, we move away from monolithic scripts. The Data Pipeline is now a chain of independent **Cells (Blocks)**. 
*   **Config-Driven**: The pipeline topology is defined entirely in YAML, not Python code.
*   **Hot-Swappable**: You can swap a `LegacyV3Adapter` for a new `RuntimeLoaderBlock` just by changing a string in the config.
*   **Strict Contracts**: Every Cell must adhere to the `Block` interface (`init`, `process`, `get_state`).

## Key Architectural Shifts from V3
1.  **The Block Interface**: A universal contract for data processing units.
2.  **Registry-First**: All components (Models, Optimizers, Data Blocks) are instantiated via a central Registry.
3.  **Data Firewall**: We strictly separate Data Processing (Offline/Online) from Model Training.
4.  **Bottleneck Benchmarking**: Mandatory hardware profiling before training starts.

### Workspace Rules & Agentic Workflow
## 1. The Golden Rule: Test-Driven Development (TDD)
*   **Never** write functional code without first writing a failing test.
*   **Workflow**: `Write Test` -> `Run (Fail)` -> `Write Implementation` -> `Run (Pass)` -> `Refactor`.

## 2. The "Mock First" Protocol
*   **Rule**: Before writing the real DataProcessor/Loader, you MUST write a `MockDataProcessor` that generates synthetic random data in the correct shape.
*   **Validation**: The entire training loop must run on Mock Data for 1 epoch (Dry Run) to prove shapes align. Only then do we implement real file I/O.

## 3. The "Bottleneck Gate"
*   **Rule**: You are forbidden from implementing the full `DeepLearningRunner` until `scripts/benchmarks/cpu_throughput.py` proves the DataLoader can sustain > 5 batches/second.

## 4. Config First, Code Second
*   **Rule**: Before implementing a class (e.g., `DeepLearningRunner`), define its configuration schema in `src/core/config.py` and `config/defaults.yaml`. The Config is the contract.
*   **No Magic Numbers**: Do not hardcode default values in function signatures. Read them from the Config object.

## 5. Module Boundaries
*   **Data** modules must never import **Model** modules. They communicate via Schemas/Tensors only.
*   **Error Handling**: If unsure about a data path or schema, **ASK** the user. Do not assume defaults.
