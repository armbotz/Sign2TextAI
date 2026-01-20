import argparse
import subprocess
import os
import sys
from omegaconf import OmegaConf

def main():
    parser = argparse.ArgumentParser(description="Universal ML v2 Sweeper")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    
    # Load config
    # Supports "experiments" list
    config = OmegaConf.load(args.config)
    
    if "experiments" not in config:
        print("Expected 'experiments' list in config.")
        return

    base_config_path = config.get("base_config")
    
    for i, exp in enumerate(config.experiments):
        run_name = exp.name
        print(f"\n[{i+1}/{len(config.experiments)}] Launching {run_name}...")
        
        # Build command: python scripts/train.py --config base --overrides ...
        cmd = [sys.executable, "scripts/train.py", "--config", base_config_path]
        
        # Construct Overrides
        # We need to pass the base_config PLUS the specific experiment params
        
        # 1. Base Parameters (Global in sweep file)
        overrides = []
        if "parameters" in config:
            for k, v in config.parameters.items():
                overrides.append(f"{k}={v}")
                
        # 2. Experiment Specifics
        # (Assuming exp is a dict of overrides besides 'name')
        for k, v in exp.items():
            if k == "name": continue
            overrides.append(f"{k}={v}")
            
        # Add run_dir override
        overrides.append(f"run_dir=experiments/{run_name}")
        
        if overrides:
            cmd.append("--overrides")
            cmd.extend(overrides)
            
        print(f"Command: {' '.join(cmd)}")
        
        # Run
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Run {run_name} failed with error: {e}")
            # Continue or break?
            # break
            
if __name__ == "__main__":
    main()
