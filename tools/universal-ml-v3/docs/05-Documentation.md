# Documentation

### Universal ML v3: Vision & Strategy
## Vision
A fully modular, data-agnostic Machine Learning pipeline designed for high-performance training on consumer hardware (High RAM, Limited VRAM). 

## The "Data Firewall" Philosophy
We treat the Data Pipeline as a separate, critical software product. We do not touch PyTorch Models until we can prove we can stream data from Disk -> RAM -> Tensor at maximum speed. 

## Key Architectural Shifts from v2
1.  **Data Adapters**: Pluggable modules that translate raw dataset schemas into standardized Model Inputs (Tensors). No more changing model code for new datasets.
2.  **Arrow Memory Mapping**: Solves the CPU/RAM bottleneck by pre-converting sharded Parquets into a single, memory-mapped PyArrow cache.
3.  **Hybrid Roadmap**: We use a **Waterfall** approach for the Data Pipeline (strict, linear, validated) and an **Incremental** approach for the Modeling Engine (agile, expanding complexity).
4.  **Bottleneck Benchmarking**: We explicitly code and run `cpu_throughput.py` and `aug_strategy_compare.py` *before* the first training loop. If the CPU cannot feed the GPU, we do not proceed.
5.  **Strict Configuration**: Pydantic-based configuration validation to ensure type safety and prevent 'silent' errors.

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

## 6. Plan Before Code
*   **Rule**: Do not start coding a complex feature until you have updated the documentation or plan to explain *how* you will do it. This prevents 'improvisation'.
*   **Skills**: If you solve a complex problem (e.g., 'How to add a new Model'), write a checklist in `docs/skills/` for future reference.
