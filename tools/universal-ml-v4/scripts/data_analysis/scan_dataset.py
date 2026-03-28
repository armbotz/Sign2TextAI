"""
Dataset Scan Script — Computes global Mean/Std for keypoints using Welford's algorithm.

Run once before training. Results are saved as stats.json next to the Arrow files
and automatically loaded by train.py for normalization.

Usage:
    $env:PYTHONPATH="."; .venv/Scripts/python scripts/scan_dataset.py --config config/asl_signnet_v2.yaml
"""
import argparse
import os
import logging
from src.core.config import load_config
from src.core.registry import auto_discover, get as get_from_registry
from src.data.scan import DatasetScanJob

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ScanScript")


def main():
    parser = argparse.ArgumentParser(description="Compute dataset statistics (Mean/Std)")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    args = parser.parse_args()

    # Discover all registered components
    auto_discover("src")

    config = load_config(args.config, [])
    logger.info(f"Config loaded from {args.config}")

    # Build source from train Arrow path
    train_source = get_from_registry("blocks", "ArrowSourceBlock")({
        "arrow_path": config.data.train_path,
        "split": "train"
    })
    logger.info(f"Train source loaded: {len(train_source)} samples")

    # Output dir is the directory containing the Arrow files
    output_dir = os.path.dirname(config.data.train_path)

    scan_config = {
        "output_dir": output_dir,
        "feature_dim": 3,  # x, y, z per landmark
    }

    # Only add tokenizer if seq2seq mode
    task_mode = getattr(config.data, "task_mode", "classification")
    if task_mode == "seq2seq":
        scan_config["tokenizer_name"] = config.data.tokenizer_name

    job = DatasetScanJob(train_source, scan_config)
    stats = job.run()

    logger.info(f"Scan complete. Stats saved to {output_dir}/stats.json")
    logger.info(f"  Mean: {stats['mean']}")
    logger.info(f"  Std:  {stats['std']}")
    logger.info(f"  Count: {stats['count']} data points")


if __name__ == "__main__":
    main()
