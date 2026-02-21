import argparse
import yaml
import os
import signal
import logging
from typing import List, Dict
from src.core.system import set_high_priority
from src.execution.queue import JobScheduler
from src.core.registry import auto_discover

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("SweepScript")

def _handle_interrupt(signum, frame):
    logger.warning("Interrupt received. Signal JobScheduler to stop after current job.")
    # The actual stop logic is usually handled by a flag in the scheduler
    # For now, we rely on the Exception catching in run_all

def _load_sweep_manifest(path: str) -> List[Dict]:
    with open(path, 'r') as f:
        manifest = yaml.safe_load(f)
    if not isinstance(manifest, list):
        raise ValueError("Sweep manifest must be a list of job configs.")
    return manifest

def _filter_completed_jobs(jobs: List[Dict]) -> List[Dict]:
    """
    Check if job output directory exists and contains '.finished' marker.
    """
    remaining = []
    for job in jobs:
        run_dir = job.get("run_dir")
        if run_dir and os.path.exists(os.path.join(run_dir, ".finished")):
            logger.info(f"Skipping completed job: {job.get('name', 'unnamed')}")
            continue
        remaining.append(job)
    return remaining

def main():
    parser = argparse.ArgumentParser(description="Universal ML v4 Sweep Orchestrator")
    parser.add_argument("--manifest", type=str, required=True, help="Path to sweep manifest YAML")
    args = parser.parse_args()

    # 1. Auto-discover
    auto_discover("src")

    set_high_priority()
    signal.signal(signal.SIGINT, _handle_interrupt)

    # 2. Load manifest
    try:
        jobs = _load_sweep_manifest(args.manifest)
    except Exception as e:
        logger.error(f"Failed to load manifest: {e}")
        return

    # 3. Filter completed
    remaining_jobs = _filter_completed_jobs(jobs)
    
    # 4. Run real scheduler
    scheduler = JobScheduler(remaining_jobs)
    scheduler.run_all()

if __name__ == "__main__":
    main()
