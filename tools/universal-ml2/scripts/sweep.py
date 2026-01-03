import argparse
import itertools
from omegaconf import OmegaConf

def main():
    parser = argparse.ArgumentParser(description="Universal ML v2 Sweeper")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    
    # Load sweep config
    # Expecting format:
    # sweep:
    #   lr: [1e-3, 1e-4]
    #   batch_size: [32, 64]
    
    config = OmegaConf.load(args.config)
    
    if "sweep" not in config:
        print("No sweep section found in config.")
        return

    sweep_params = config.sweep
    keys = list(sweep_params.keys())
    values = list(sweep_params.values())
    
    # Cartesian Product
    combinations = list(itertools.product(*values))
    
    print(f"Starting Sweep over {len(combinations)} combinations...")
    
    for i, combo in enumerate(combinations):
        overrides = [f"{k}={v}" for k, v in zip(keys, combo)]
        print(f"Ref Run {i+1}/{len(combinations)}: {overrides}")
        
        # Here we would call subprocess.run(['python', 'scripts/train.py', ...])
        # or separate process.
        
if __name__ == "__main__":
    main()
