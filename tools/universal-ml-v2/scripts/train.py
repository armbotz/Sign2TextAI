import argparse
import os
import sys

# Critical for Fragmentation on Consumer GPUs
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Ensure src is in path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.core.config_parser import ConfigParser
from src.engine.runners.deep_learning import SimpleTrainer
# Import all modules to trigger registration
import src.modeling.layers.atomic 
import src.modeling.layers.blocks # Register Blocks
import src.modeling.meta_arch

def main():
    parser = argparse.ArgumentParser(description="Universal ML v2 Trainer")
    parser.add_argument("config", help="Path to YAML config")
    parser.add_argument("overrides", nargs="*", help="Key=Value overrides")
    args = parser.parse_args()
    
    # 1. Load Config
    print(f"Loading config from {args.config}...")
    cfg = ConfigParser.load(args.config, args.overrides)
    
    # Convert OmegaConf to Dict for runner
    from omegaconf import OmegaConf
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    
    # 2. Run
    # Create Output Dir (Mock for Incr 1)
    out_dir = "experiments/debug_run"
    os.makedirs(out_dir, exist_ok=True)
    
    runner = SimpleTrainer(cfg_dict, out_dir)
    runner.run()

if __name__ == "__main__":
    main()
