import argparse
import sys
import yaml
import time
from pathlib import Path
from typing import List, Dict, Any
from omegaconf import OmegaConf

from core.engine import Engine
from utils.config import load_config
from main import get_data_provider, get_model_adapter, get_device

def run_experiment(exp_config: Dict, base_config_path: str, overrides: List[str]) -> Dict[str, Any]:
    """Runs a single experiment and returns metrics."""
    print(f"\n{'='*50}")
    print(f"Running Experiment: {exp_config['name']}")
    print(f"{'='*50}\n")
    
    # Load config with overrides
    config = load_config(base_config_path, overrides)
    
    # Override log_dir to be inside sweep directory
    sweep_dir = Path(config.get('trainer', {}).get('log_dir', 'reports/runs')) / "sweeps" / exp_config['name']
    config.trainer.log_dir = str(sweep_dir.parent) # Engine appends run_timestamp, we want to control it better?
    # Actually Engine appends run_timestamp. Let's just set log_dir to sweep root, 
    # and let Engine create a timestamped folder. 
    # Better: We want to know exactly where it went.
    # For now, let's trust Engine's logging.
    
    device = get_device(config)
    
    # Init Components
    data = get_data_provider(config)
    
    # Get steps per epoch for scheduler
    train_loader = data.get_train_loader()
    try:
        steps_per_epoch = len(train_loader)
    except TypeError:
        # Fallback if __len__ fails (shouldn't happen now)
        steps_per_epoch = None
        
    model = get_model_adapter(config, device, steps_per_epoch)
    
    engine = Engine(config, data, model)
    
    # Run
    start_time = time.time()
    engine.run()
    duration = time.time() - start_time
    
    # Extract Metrics
    best_val_loss = engine.state.best_metrics.get('val_loss', float('inf'))
    
    return {
        "name": exp_config['name'],
        "best_val_loss": best_val_loss,
        "duration": duration,
        "log_dir": str(engine.run_dir.resolve()),
        "overrides": overrides
    }

def generate_sweep_report(sweep_name: str, results: List[Dict]):
    """Generates a summary HTML report for the sweep."""
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    report_path = Path("reports") / "sweeps" / f"{sweep_name}_{timestamp}.html"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Sort by Best Val Loss
    results.sort(key=lambda x: x['best_val_loss'])
    
    # Top 10
    top_10 = results[:10]
    
    def format_overrides(overrides):
        return "<br>".join(overrides)
    
    def create_table_rows(data):
        rows = ""
        for r in data:
            # Ensure path is suitable for href (forward slashes)
            log_path = Path(r['log_dir']).as_posix()
            rows += f"""
            <tr>
                <td>{r['name']}</td>
                <td><strong>{r['best_val_loss']:.4f}</strong></td>
                <td>{r['duration']:.2f}s</td>
                <td class="params">{format_overrides(r['overrides'])}</td>
                <td><a href="file:///{log_path}" class="path">{r['log_dir']}</a></td>
            </tr>
            """
        return rows

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Sweep Report: {sweep_name}</title>
        <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; padding: 20px; background-color: #f9f9f9; color: #333; }}
            h1, h2 {{ color: #2c3e50; }}
            .container {{ max-width: 1200px; margin: 0 auto; }}
            .card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 30px; }}
            table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
            th, td {{ border-bottom: 1px solid #eee; padding: 12px; text-align: left; }}
            th {{ background-color: #f8f9fa; color: #666; font-weight: 600; }}
            tr:hover {{ background-color: #f5f5f5; }}
            .params {{ font-family: monospace; font-size: 0.9em; color: #555; }}
            .path {{ font-family: monospace; font-size: 0.85em; color: #0277bd; text-decoration: none; }}
            .path:hover {{ text-decoration: underline; }}
            .badge {{ background-color: #e1f5fe; color: #0277bd; padding: 4px 8px; border-radius: 4px; font-size: 0.85em; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Sweep Report: {sweep_name}</h1>
            <p>Generated on: {timestamp}</p>
            
            <div class="card">
                <h2>🏆 Top 10 Leaderboard</h2>
                <table>
                    <tr>
                        <th>Experiment</th>
                        <th>Best Val Loss</th>
                        <th>Duration</th>
                        <th>Hyperparameters</th>
                        <th>Log Dir</th>
                    </tr>
                    {create_table_rows(top_10)}
                </table>
            </div>
            
            <div class="card">
                <h2>📊 All Results ({len(results)})</h2>
                <table>
                    <tr>
                        <th>Experiment</th>
                        <th>Best Val Loss</th>
                        <th>Duration</th>
                        <th>Hyperparameters</th>
                        <th>Log Dir</th>
                    </tr>
                    {create_table_rows(results)}
                </table>
            </div>
        </div>
    </body>
    </html>
    """
    
    with open(report_path, "w", encoding='utf-8') as f:
        f.write(html)
        
    print(f"\nSweep Report generated at: file:///{report_path.resolve().as_posix()}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to sweep config file")
    args = parser.parse_args()
    
    sweep_conf = yaml.safe_load(open(args.config))
    sweep_name = sweep_conf.get('sweep', {}).get('name', 'unnamed_sweep')
    base_config_path = sweep_conf.get('sweep', {}).get('base_config')
    experiments = sweep_conf.get('sweep', {}).get('experiments', [])
    
    results = []
    
    try:
        for exp in experiments:
            overrides = exp.get('overrides', [])
            try:
                res = run_experiment(exp, base_config_path, overrides)
                results.append(res)
            except Exception as e:
                print(f"Experiment {exp['name']} failed: {e}")
                import traceback
                traceback.print_exc()
                results.append({
                    "name": exp['name'],
                    "best_val_loss": float('inf'),
                    "duration": 0,
                    "log_dir": "FAILED",
                    "overrides": overrides
                })
    except KeyboardInterrupt:
        print("\n\nSweep interrupted by user. Generating report for completed experiments...")
    
    if results:
        generate_sweep_report(sweep_name, results)
    else:
        print("No results to report.")

if __name__ == "__main__":
    main()
