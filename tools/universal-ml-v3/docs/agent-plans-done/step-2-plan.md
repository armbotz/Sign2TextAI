Implementation Plan - Step 2: Core Infrastructure (Config & Registry)

This step builds the "nervous system" of the application: strict configuration management using Pydantic + Hydra/OmegaConf and a Component Registry to decouple config strings from Python classes.



User Review Required

NOTE

No critical user review items. This is foundational code.

Proposed Changes

Core Infrastructure

[NEW] 

src/core/config.py

Classes:TrainingConfig: Pydantic model for training settings (lr, epochs, batch_size).

DataConfig: Pydantic model for data paths and parameters.

ModelConfig: Pydantic model for architecture definition.

AppConfig: Root config combining all valid sub-configs.

Functionality:load_config(path: str, overrides: list = None) -> AppConfig: Utility to load YAML and merge with CLI args.

[NEW] 

src/core/registry.py

Functionality:Registry class with register decorator.

Support for multiple registries: MODELS, DATASETS, TASKS, OPTIMIZERS, SCHEDULERS.

Auto-discovery utility to import modules in src/ to trigger registration.

[NEW] 

src/core/io.py

Functionality:IOManager class for path handling.

ensure_dir, get_run_dir (versioned run folders).

save_json, load_json helpers.

[NEW] 

src/core/system.py

Functionality:configure_system(): Sets Windows process priority to HIGH.

seed_everything(seed): Sets random seeds.

Configuration

[NEW] 

config/defaults.yaml

Base configuration mirroring the Pydantic structure.

Verification Plan

Automated Tests

[NEW] 

tests/core/test_config.py

Test loading valid defaults.yaml.

Test type validation failure (e.g., negative learning rate).

Test CLI overrides.

[NEW] 

tests/core/test_registry.py

Register a dummy class.

Retrieve it by name.

Fail on non-existent key.

Manual Verification

Run pytest and ensure all core tests pass.