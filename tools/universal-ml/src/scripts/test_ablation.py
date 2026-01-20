
import os
import sys
import torch
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm
import pandas as pd

# Add src to path
# __file__ = src/scripts/test_ablation.py
# parent = src/scripts
# parent.parent = src
SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

from core.engine import Engine
from data.asl import ASLDataProvider
from models.pytorch import PyTorchAdapter
from utils.logging import get_logger

logger = get_logger(__name__)

# --- Ablation Config ---
# Indices provided by user for Dim 1147
ABLATION_GROUPS = {
    "Pose (Body)": list(range(0, 80)),
    "Face (Landmarks)": list(range(80, 440)),
    "Left Hand": list(range(440, 650)),
    "Right Hand": list(range(650, 860)),
    
    # Geometry
    "Static Bones": list(range(860, 998)),
    "Face Star Vectors": list(range(998, 1106)),
    "Joint Angles": list(range(1106, 1138)),
    "Interaction Vectors": list(range(1138, 1147)),
    
    # Composite Groups
    "All Face (Landmarks + Star)": list(range(80, 440)) + list(range(998, 1106)),
    "Both Hands": list(range(440, 860))
}

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def run_ablation(checkpoint_path, data_root=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 1. Load Checkpoint & Config
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    
    # Handle DictConfig (OmegaConf)
    if hasattr(config, 'keys'):
        pass # It's dict-like
    else:
        # Convert OmegaConf to dict if needed, or PyTorchAdapter handles it?
        # PyTorchAdapter expects dict. OmegaConf is dict-like.
        pass
    
    # Override data root if provided
    if data_root:
        config['data']['data_root'] = data_root

    # --- Auto-Filter Ablation Groups by Input Dim ---
    input_dim = config.get('model', {}).get('input_dim', 1147)
    logger.info(f"Model Input Dim: {input_dim}")
    
    active_ablation_groups = {}
    for name, indices in ABLATION_GROUPS.items():
        # Filter indices valid for this model
        valid_indices = [idx for idx in indices if idx < input_dim]
        
        if valid_indices:
            if len(valid_indices) < len(indices):
                logger.warning(f"Group '{name}' truncated from {len(indices)} to {len(valid_indices)} features (Input Dim Limit).")
            active_ablation_groups[name] = valid_indices
        else:
            logger.info(f"Skipping Group '{name}': All indices out of bounds for Input Dim {input_dim}")
            
    # 2. Init Model
    # We use PyTorchAdapter to handle loading, but we need to inject the checkpoint state
    model_adapter = PyTorchAdapter(config, device=device)
    model_adapter.model.load_state_dict(checkpoint['model_state_dict'])
    model_adapter.model.eval()

    # 3. Init Data Loader
    datamodule = ASLDataProvider(config)
    # ASLDataProvider inits in __init__, no setup() method needed.
    # datamodule.setup() 
    val_loader = datamodule.get_val_loader()
    
    logger.info(f"Validation Set Size: {len(val_loader)} batches")
    
    # 4. Baseline Evaluation
    logger.info("--- Running Baseline (All Features) ---")
    baseline_metrics = validate(model_adapter, val_loader, mask_indices=None)
    results = []
    results.append({
        "Experiment": "Baseline (All)",
        "BLEU": baseline_metrics.get('val_bleu', 0.0),
        "Loss": baseline_metrics.get('val_loss', 0.0),
        "Diff (%)": 0.0
    })
    logger.info(f"Baseline BLEU: {baseline_metrics.get('val_bleu', 0.0):.4f}")
    
    # 5. Ablation Loop
    for name, indices in active_ablation_groups.items():
        logger.info(f"--- Ablating: {name} ({len(indices)} features) ---")
        metrics = validate(model_adapter, val_loader, mask_indices=indices)
        
        bleu = metrics.get('val_bleu', 0.0)
        diff = bleu - baseline_metrics.get('val_bleu', 0.0)
        
        logger.info(f"Result: BLEU={bleu:.4f} (Diff: {diff:.4f})")
        
        results.append({
            "Experiment": f"Remove {name}",
            "BLEU": bleu,
            "Loss": metrics.get('val_loss', 0.0),
            "Diff (%)": diff
        })

    # 6. Report
    df = pd.DataFrame(results)
    print("\n=== Ablation Results ===")
    print(df.to_string(index=False))
    
    # Save
    report_path = Path(checkpoint_path).parent / "ablation_report.csv"
    df.to_csv(report_path, index=False)
    logger.info(f"Saved report to {report_path}")

def validate(model_adapter, loader, mask_indices=None):
    """
    Runs validation with optional input masking.
    mask_indices: List of flattened indices to set to ZERO.
    """
    total_loss = 0
    total_samples = 0
    all_preds = []
    all_targets = []
    
    model_adapter.model.eval()
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc="Validating", leave=False)):
            # Move to device
            batch = {k: v.to(model_adapter.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # --- APPLY ABLATION ---
            if mask_indices is not None and 'keypoints' in batch:
                # batch['keypoints'] usually (B, T, D)
                # We zero out the specific dimension indices
                mask_tensor = torch.ones(batch['keypoints'].shape[-1], device=model_adapter.device)
                mask_tensor[mask_indices] = 0.0
                
                # Broadcast multiplication: (B, T, D) * (D,)
                batch['keypoints'] = batch['keypoints'] * mask_tensor
            
            # Run Step
            metrics = model_adapter.val_step(batch)
            
            # Accumulate
            loss = metrics.get('val_loss', 0.0)
            if isinstance(loss, torch.Tensor): loss = loss.item()
            
            total_loss += loss
            
            if 'preds' in metrics:
                all_preds.extend(metrics['preds'])
            if 'targets' in metrics:
                all_targets.extend(metrics['targets'])
                
    # Calculate Macro Metrics
    final_metrics = {'val_loss': total_loss / max(1, len(loader))}
    
    if hasattr(model_adapter, 'bleu') and all_preds:
        try:
            # Wrap targets for torchmetrics: List[List[str]]
            wrapped_targets = [[t] for t in all_targets]
            final_metrics['val_bleu'] = model_adapter.bleu(all_preds, wrapped_targets).item()
        except Exception as e:
            logger.error(f"Metric calc failed: {e}")
            final_metrics['val_bleu'] = 0.0
            
    return final_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=str, help="Path to model checkpoint (.ckpt)")
    parser.add_argument("--data_root", type=str, default=None, help="Override data root")
    args = parser.parse_args()
    
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        sys.exit(1)
        
    run_ablation(args.checkpoint, args.data_root)
