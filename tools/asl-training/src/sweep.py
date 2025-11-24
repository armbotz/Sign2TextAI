import argparse
import itertools
import yaml
import subprocess
import sys
import os
import pandas as pd
from datetime import datetime
from pathlib import Path

def run_sweep(base_config_path: str, dry_run: bool = False):
    # 1. Define Sweep Grid
    grid = {
        'model.type': ['baseline', 'tcn'],
        'training.lr': [1e-3, 5e-4, 1e-4],
        'model.hidden_dim': [256, 512],
        'model.num_layers': [2, 4],
    }
    
    # TCN specific (only applies if model.type == tcn)
    tcn_grid = {
        'model.kernel_size': [3, 5]
    }
    
    # Load base config
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)
        
    # Generate combinations
    keys, values = zip(*grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    results = []
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_file = f"sweep_results_{timestamp}.csv"
    
    print(f"Starting sweep with {len(combinations)} base combinations...")
    if dry_run:
        print("DRY RUN MODE: Will run 1 batch per config.")
        
    for i, combo in enumerate(combinations):
        # Handle TCN specifics
        current_grid = [combo]
        if combo['model.type'] == 'tcn':
            # Expand with TCN specific params
            tcn_keys, tcn_values = zip(*tcn_grid.items())
            tcn_combos = [dict(zip(tcn_keys, v)) for v in itertools.product(*tcn_values)]
            
            expanded = []
            for t in tcn_combos:
                c = combo.copy()
                c.update(t)
                expanded.append(c)
            current_grid = expanded
            
        for config_params in current_grid:
            # Create Run Config
            run_config = base_config.copy()
            
            # Apply params (nested dict update)
            for k, v in config_params.items():
                section, key = k.split('.')
                if section not in run_config:
                    run_config[section] = {}
                run_config[section][key] = v
            
            # Save temp config
            temp_config_path = f"configs/temp_sweep_{i}.yaml"
            with open(temp_config_path, 'w') as f:
                yaml.dump(run_config, f)
                
            print(f"\n--- Running Config: {config_params} ---")
            
            # Construct Command
            cmd = [sys.executable, "-m", "src.train", "--config", temp_config_path]
            if dry_run:
                cmd.append("--dry-run")
                
            # Run
            start_time = datetime.now()
            try:
                subprocess.run(cmd, check=True)
                status = "PASS"
            except subprocess.CalledProcessError:
                status = "FAIL"
            except KeyboardInterrupt:
                print("Sweep interrupted by user.")
                return
            
            duration = (datetime.now() - start_time).total_seconds()
            
            # Log Result
            result = config_params.copy()
            result['status'] = status
            result['duration'] = duration
            results.append(result)
            
            # Save intermediate results
            pd.DataFrame(results).to_csv(results_file, index=False)
            
            # Cleanup
            if os.path.exists(temp_config_path):
                os.remove(temp_config_path)
                
    print(f"\nSweep Complete! Results saved to {results_file}")
    print(pd.DataFrame(results))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Run sanity check (1 batch)")
    args = parser.parse_args()
    
    run_sweep(args.config, args.dry_run)
