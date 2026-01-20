---
trigger: always_on
---

These rules are strictly enforced to ensure code quality and maintainability in the Universal ML v3 project.

1.  **NO PLACEHOLDERS**: Never leave code as `pass` or `# TODO`. If logic is complex, ask the user. If simple, implement it fully.
2.  **CONFIG FIRST**: Before implementing a class (e.g., `DeepLearningRunner`), define its configuration schema in `src/core/config.py` and `config/defaults.yaml`. The Config is the contract.
3.  **NO MAGIC NUMBERS**: Do not hardcode default values (e.g., `lr=0.001`) in function signatures. Read them from the Config object. The only allowed defaults are `None`.
4.  **TEST HIERARCHY**:
    1.  **Unit Test** (Mocked inputs).
    2.  **Integration Test** (Real components, Mock data).
    3.  **Dry Run** (Real components, Real data, 1 batch).
    *Code is not 'Done' until level 3 passes.*
5.  **STRICT DOCS**: Update `docs/api_reference.md` and `docs/architecture.md` immediately after modifying core components. Do not wait for a 'cleanup' phase.
6.  **PLAN BEFORE CODE**: Before modifying any `.py` file for a new feature, update the Implementation Plan/Docs to reflect the change. Request user confirmation if the scope > 1 file.
7.  **ASK ON AMBIGUITY**: If a mathematical operation depends on dataset specifics (e.g., Adjacency Matrix construction), STOP and ask the user for the schema/indices.
8.  **FILE IMMUTABILITY**: Once a module (e.g., `src/core/registry.py`) is marked 'Complete' in a previous step, do not modify it unless absolutely necessary for a bugfix. Extend, don't rewrite.
9.  **TERMINAL COMMANDS**: If you get errors with package not installed when running python files, please make sure you are using the .venv inside universal ml v3 that should be setup and ready after first step of the plan
10. **NEW PACKAGES**: When in need to add new packages with pip, please add then to pyproject first or to the setup_env.bat (for things like torch cuda 11.8), and then run the installation, so everything is kept in order and reproducable in future.
11. **Decorators**: When adding a new class that belongs to a Registry (Model, Loss, Adapter, etc.), ALWAYS decorate it immediately with @REGISTRY.register(). Do not wait for a cleanup phase.
12. **Pivots**: If anything you expected to go smoothly fails and you had to devciate in any way from our plan or context, you must tell the user about what changed, and the pivot you did. Preferably no pivots before user confirmation.