import argparse
import sys
import copy
from pathlib import Path
import yaml
import os

# Suppress HuggingFace Hub Symlink Warning (Windows)
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

# Add src to path
sys.path.append(str(Path(__file__).parent))

from utils.config import load_config
from utils.logging import setup_logging, get_logger
from core.engine import Engine
from main import get_data_provider, get_model_adapter, get_device
from omegaconf import OmegaConf

logger = get_logger(__name__)

def set_high_priority():
    """Sets the process priority to HIGH on Windows to prevent background throttling."""
    import sys
    import os
    
    if sys.platform == 'win32':
        # Try psutil first (cleaner)
        try:
            import psutil
            p = psutil.Process(os.getpid())
            p.nice(psutil.HIGH_PRIORITY_CLASS)
            logger.info("⚡ Process priority set to HIGH via psutil (Anti-Throttling Enabled)")
            return
        except ImportError:
            pass # Fallback to ctypes
        except Exception as e:
            logger.warning(f"⚠️ psutil failed to set priority: {e}")

        # Fallback to ctypes
        try:
            import ctypes
            from ctypes import wintypes
            kernel32 = ctypes.windll.kernel32
            
            # CRITICAL: Define types to prevent 64-bit handle truncation
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.SetPriorityClass.restype = wintypes.BOOL
            
            # HIGH_PRIORITY_CLASS = 0x00000080
            handle = kernel32.GetCurrentProcess()
            success = kernel32.SetPriorityClass(handle, 0x00000080)
            
            if success:
                logger.info("⚡ Process priority set to HIGH via ctypes (Anti-Throttling Enabled)")
            else:
                error_code = kernel32.GetLastError()
                logger.warning(f"⚠️ Failed to set process priority via ctypes. Error Code: {error_code}")
        except Exception as e:
            logger.warning(f"⚠️ Could not set process priority: {e}")



def merge_overrides(config, overrides):
    """
    Applies a list of dot-notation overrides to a config dictionary.
    Example: "model.type=tcn" -> config['model']['type'] = 'tcn'
    """
    for override in overrides:
        key, value = override.split('=', 1)
        
        # Parse value (int, float, bool, str)
        if value.lower() == 'true': value = True
        elif value.lower() == 'false': value = False
        else:
            try:
                if '.' in value: value = float(value)
                else: value = int(value)
            except ValueError:
                pass # Keep as string
        
        # Navigate and set
        parts = key.split('.')
        current = config
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = value
    return config

def get_next_sweep_id(log_dir: Path, experiment_name: str) -> int:
    """
    Scans log_dir for folders matching '{N}_{experiment_name}' or '{N}_{experiment_name}_*'.
    Returns max(N) + 1.
    """
    if not log_dir.exists():
        return 1
    
    max_id = 0
    expected_start = f"_{experiment_name}"
    
    for path in log_dir.iterdir():
        if path.is_dir():
            parts = path.name.split('_')
            if parts[0].isdigit():
                current_id = int(parts[0])
                # Check if the rest of the folder name matches the experiment name
                # We check if path.name starts with "{current_id}_{experiment_name}"
                # This covers "1_tcn" and "1_tcn_baseline" and "1_tcn_old_suffix"
                prefix = f"{current_id}_{experiment_name}"
                if path.name == prefix or path.name.startswith(prefix + "_"):
                    max_id = max(max_id, current_id)
    return max_id + 1

def run_experiment(base_config, experiment, sweep_name):
    name = experiment['name']
    overrides = experiment['overrides']
    resume_id = experiment.get('resume_id', None)
    
    # Determine Sweep ID for this specific experiment
    if resume_id is not None and resume_id > 0:
        sweep_id = resume_id
        logger.info(f"♻️ Resuming Experiment '{name}' with Sweep ID: {sweep_id}")
    else:
        # Calculate next ID for this experiment name
        log_dir = Path(base_config.get('trainer', {}).get('log_dir', 'reports/runs'))
        sweep_id = get_next_sweep_id(log_dir, name)
        logger.info(f"🆕 Starting Experiment '{name}' with New Sweep ID: {sweep_id}")

    # Construct Run Name: ID_ModelName
    run_name = f"{sweep_id}_{name}"
    
    # Validation: If resuming, check if directory exists
    log_dir = Path(base_config.get('trainer', {}).get('log_dir', 'reports/runs'))
    run_dir = log_dir / run_name
    
    if resume_id is not None and resume_id > 0 and not run_dir.exists():
        logger.warning(f"⚠️ Resume requested (ID {resume_id}) but directory {run_dir} does not exist!")
        # We proceed anyway, it will just start fresh in that folder
    
    logger.info(f"🚀 Starting Run: {run_name}")
    
    # Deep copy base config to avoid polluting other runs
    config = copy.deepcopy(base_config)
    
    # Apply overrides using OmegaConf (Robust handling of nested keys and types)
    if overrides:
        try:
             # Ensure overrides is a list of strings
             override_conf = OmegaConf.from_dotlist(overrides)
             config = OmegaConf.merge(config, override_conf)
        except Exception as e:
             logger.error(f"⚠️ Failed to apply overrides via OmegaConf: {e}")
             # Fallback or re-raise? Re-raise is safer to avoid silent failures.
             raise e
    config['experiment_name'] = name
    config['run_name'] = run_name # Pass explicit run name to Engine
    
    # Pass resume_checkpoint_type to config so Engine can see it
    if 'resume_checkpoint_type' in experiment:
        if 'trainer' not in config: config['trainer'] = {}
        config['trainer']['resume_checkpoint_type'] = experiment['resume_checkpoint_type']
    
    # Initialize Components
    data_provider = get_data_provider(config)
    device = get_device(config)
    
    train_loader = data_provider.get_train_loader()
    steps_per_epoch = len(train_loader)
    
    model_adapter = get_model_adapter(config, device, steps_per_epoch)
    
    # Run Engine
    engine = Engine(config, data_provider, model_adapter)
    engine.run()
    
    logger.info(f"✅ Run {run_name} Completed.")

def main():
    parser = argparse.ArgumentParser(description="Universal ML Sweep Runner")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("overrides", nargs="*", help="Config overrides (e.g. training.epochs=5)")
    args = parser.parse_args()
    
    # 0. Anti-Throttling
    set_high_priority()
    
    # Load Config
    with open(args.config, 'r') as f:
        config_data = yaml.safe_load(f)
        
    # Check if it's a Sweep Config or a Single Run Config
    if 'sweep' in config_data:
        # --- SWEEP MODE ---
        sweep = config_data['sweep']
        base_config_path = sweep['base_config']
        experiments = sweep['experiments']
        sweep_name = sweep['name']
        
        logger.info(f"🔁 Running Sweep: {sweep_name}")
        logger.info(f"   Base Config: {base_config_path}")
        logger.info(f"   Found {len(experiments)} experiments.")
        
        # Load Base Config
        base_config = load_config(base_config_path)
        
        # Apply Global Overrides
        global_overrides = sweep.get('global_overrides', [])
        if global_overrides:
            logger.info(f"   Applying {len(global_overrides)} Global Overrides...")
            try:
                base_config = OmegaConf.merge(base_config, OmegaConf.from_dotlist(global_overrides))
            except Exception as e:
                logger.error(f"❌ Failed to apply global overrides: {e}")
                sys.exit(1)
        
        # Run Experiments
        for exp in experiments:
            try:
                run_experiment(base_config, exp, sweep_name)
            except KeyboardInterrupt:
                logger.info("🛑 Sweep Interrupted by User.")
                sys.exit(0)
            except FileNotFoundError as e:
                 if "checkpoint" in str(e):
                     logger.error(f"❌ Experiment {exp['name']} Failed: {e} - Skipping to next.")
                     continue
                 raise e
            except Exception as e:
                # Check for OOM (RuntimeError or specific class if available)
                if "out of memory" in str(e).lower() or "OutOfMemoryError" in str(type(e)):
                    logger.error(f"⚠️ OOM Detected in Experiment: {exp['name']} (Batch Size too large?)")
                    logger.error("♻️ Clearing Cache and Skipping to next experiment...")
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue

                if "DataLoader worker" in str(e) and "exited unexpectedly" in str(e):
                    logger.error(f"🛑 Experiment {exp['name']} Interrupted (DataLoader worker crash). Stopping Sweep.")
                    sys.exit(0)
                    
                logger.error(f"❌ Experiment {exp['name']} Failed: {e}")
                import traceback
                traceback.print_exc()

    else:
        # --- SINGLE RUN MODE ---
        logger.info(f"▶️  Single Run Mode Detected")
        
        # The loaded config IS the base config
        # We need to resolve imports if load_config wasn't used?
        # Actually load_config handles imports if we used it, but here we just used yaml.safe_load
        # Let's use load_config to be safe and consistent
        base_config = load_config(args.config)
        
        # Create a synthetic experiment object
        exp_name = base_config.get('experiment_name', Path(args.config).stem)
        
        experiment = {
            'name': exp_name,
            'overrides': args.overrides, # Apply CLI overrides
            'resume_id': base_config.get('resume_id', None),
            # Pass through any other relevant keys if needed
            'resume_checkpoint_type': base_config.get('trainer', {}).get('resume_checkpoint_type', 'last')
        }
        
        try:
            run_experiment(base_config, experiment, sweep_name="manual")
        except KeyboardInterrupt:
            logger.info("🛑 Run Interrupted by User.")
            sys.exit(0)
        except Exception as e:
            logger.error(f"❌ Run Failed: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    setup_logging()
    main()
