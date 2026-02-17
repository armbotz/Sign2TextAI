# Contributing to Universal ML v4

## Workflow
We follow a strict **Test-Driven Development (TDD)** approach.

1.  **Define Requirements**: Update/add to the `docs/` specifications.
2.  **Mock First**: Before implementing real I/O, write a mock generator to prove shape alignment.
3.  **Write Tests**: Implement test scenarios in the corresponding `tests/` directory.
4.  **Implement**: Write the functional code in `src/`.
5.  **Verify**: Ensure all tests pass (`pytest`).
6.  **Benchmark**: If modifying data code, run `scripts/benchmarks/cpu_throughput.py` to ensure no performance regression.

## Coding Rules
- **Config First**: All behavior should be configurable via YAML. Never hardcode hyperparameters.
- **Module Boundaries**: Data modules must never import Model modules.
- **Pydantic Validation**: Use Pydantic models in `src/core/config.py` to enforce strict type and value constraints.
- **Deterministic**: Always sort file scans and use the `worker_init_fn` for reproducible data loading.
