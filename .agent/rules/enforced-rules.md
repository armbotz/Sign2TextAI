---
trigger: always_on
---

# Universal ML v4 - Agentic Rules & Governance

These rules are strictly enforced to ensure code quality, maintainability, and architectural integrity in the Universal ML v4 project.

### 1. NO PLACEHOLDERS
* **Rule:** Never leave code as `pass` or `# TODO`.
* **Action:** If logic is complex, ask the user. If simple, implement it fully immediately.

### 2. CONFIG FIRST
* **Rule:** Before implementing a **Block** (e.g., `RuntimeLoaderBlock`), define its configuration schema in `src/core/config.py` and `config/defaults.yaml`.
* **Why:** The Config is the DNA of the cell.

### 3. NO MAGIC NUMBERS
* **Rule:** Do not hardcode default values (e.g., `lr=0.001`) in function signatures.
* **Action:** Read them from the Config object. The only allowed defaults are `None`.

### 4. TEST HIERARCHY
* **Level 1 (Unit Test):** Test the Block's logic using **Mock Proteins** (Synthetic Data Classes).
* **Level 2 (Integration Test):** Connect two Blocks (e.g., Source -> Loader) with **Mock Data**.
* **Level 3 (Dry Run):** Run the full pipeline with **Real Data** for 1 batch.
* **Success Condition:** Code is not 'Done' until level 3 passes.

### 5. STRICT DOCS
* **Rule:** Update `docs/api_reference.md` and `docs/architecture.md` immediately after modifying core components.
* **Action:** Do not wait for a 'cleanup' phase.

### 6. PLAN BEFORE CODE
* **Rule:** Before modifying any `.py` file for a new feature, update the Implementation Plan to reflect the change.
* **Action:** Request user confirmation if the scope > 1 file.

### 7. ASK ON AMBIGUITY
* **Rule:** If a mathematical operation depends on dataset specifics (e.g., Adjacency Matrix construction), STOP and ask the user for the schema.

### 8. FILE IMMUTABILITY
* **Rule:** Once a module is marked 'Complete', do not modify it unless absolutely necessary for a bugfix.
* **Action:** Extend via inheritance or composition, don't rewrite.

### 9. TERMINAL COMMANDS
* **Rule:** Always use the `.venv` python executable to prevent "Package Not Found" errors.
* **Why:** Ensures reproducibility across environments.

### 10. NEW PACKAGES
* **Rule:** Add new dependencies to `pyproject.toml` **before** installing.
* **Action:** Keep the environment reproducible.

### 11. REGISTRY & DECORATORS
* **Rule:** When adding a new Block/Model/Metric, **ALWAYS** decorate it immediately with `@REGISTRY.register()`.

### 12. PIVOTS
* **Rule:** If you must deviate from the plan (e.g., a library is incompatible), **STOP** and inform the user.
* **Action:** Do not improvise architectural changes without permission.

### 13. CELLULAR BOUNDARIES
* **Rule:** Blocks must **NEVER** import other Blocks directly.
* **Action:** They communicate only via "Proteins" (Data Types) and the Registry.