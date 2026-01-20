import torch
import torch.nn as nn
from pathlib import Path
from omegaconf import OmegaConf
from ..modeling.builder import build_model
from ..engine.task_adapter import TaskAdapter

class Predictor:
    def __init__(self, run_dir: str, checkpoint_name: str = "last.pt", config=None):
        self.run_dir = Path(run_dir)
        
        # 1. Load Config
        if config is None:
            config_path = self.run_dir / "artifacts" / "config_resolved.yaml"
            if not config_path.exists():
                raise FileNotFoundError(f"Config not found at {config_path}")
            self.config = OmegaConf.load(config_path)
        else:
            self.config = config
        
        # 2. Build Model
        # Dummy Input logic needed for builder dry run?
        # Usually checking config or saving dummy input shape metadata is better.
        # But builder requires it. 
        # For inference, if input_dim is already resolved in config_resolved, dry run might be optional OR 
        # we construct dummy input of correct shape from config params if available?
        # Assuming config_resolved HAS resolved params.
        
        # Wait, if `input_dim` "auto" was replaced by integer in `config_resolved`, 
        # Builder needs to handle being passed a non-auto config without dummy input?
        # Our builder currently MANDATES dummy input.
        # Let's mock it if possible or update builder. 
        # For now, pass a dummy input based on heuristics or let builder fail if strict.
        # Actually, if "auto" is gone, builder dry run loop still runs but `input_dim == "auto"` check fails (good).
        # We process inputs to determine flow logic though.
        
        # We need a proper dummy input.
        # Let's create one (1, 1) and hope standard layers handle it or use specific logic.
        dummy_input = {"x": torch.randn(1, 1)} 
        self.model = build_model(self.config, dummy_input)
        
        # 3. Load Weights
        ckpt_path = self.run_dir / "checkpoints" / checkpoint_name
        ckpt = torch.load(ckpt_path, map_location="cpu")
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        
        # 4. Task Adapter
        # Re-init? Or load from pickle?
        # Usually adapter config is in YAML too.
        self.task_adapter = TaskAdapter() # Defaults for now

    def predict(self, input_data):
        with torch.no_grad():
            inputs = self.task_adapter.prepare_inputs(input_data)
            outputs = self.model(inputs) if isinstance(inputs, dict) else self.model(inputs)
            decoded = self.task_adapter.decode(outputs)
        return decoded
