import argparse
import yaml
import os
import signal
import logging
from typing import List, Dict
from src.core.system import set_high_priority

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("SweepScript")

class JobSchedulerStub:
    """Placeholder for JobScheduler (Implemented in Step 15)"""
    def __init__(self, jobs: List[Dict]):
        self.jobs = jobs
    def run_all(self):
        logger.info(f"Orchestrating {len(self.jobs)} jobs...")
        for i, job in enumerate(self.jobs):
            logger.info(f"Starting Job {i+1}: {job.get('name', 'unnamed')}")

def _handle_interrupt(signum, frame):
    logger.warning("Interrupt received. Signal JobScheduler to stop after current job.")
    # In Step 15, we'll set a flag in the actual scheduler

def _load_sweep_manifest(path: str) -> List[Dict]:
    with open(path, 'r') as f:
        manifest = yaml.safe_load(f)
    if not isinstance(manifest, list):
        raise ValueError("Sweep manifest must be a list of job configs.")
    return manifest

def _filter_completed_jobs(jobs: List[Dict]) -> List[Dict]:
    # Placeholder: In Step 15, we'll check for 'finished' markers on disk
    return jobs

def main():
    parser = argparse.ArgumentParser(description="Universal ML v4 Sweep Orchestrator")
    parser.add_argument("--manifest", type=str, required=True, help="Path to sweep manifest YAML")
    args = parser.parse_args()

    set_high_priority()
    signal.signal(signal.SIGINT, _handle_interrupt)

    # 1. Load manifest
    try:
        jobs = _load_sweep_manifest(args.manifest)
    except Exception as e:
        logger.error(f"Failed to load manifest: {e}")
        return

    # 2. Filter completed
    remaining_jobs = _filter_completed_jobs(jobs)
    
    # 3. Run
    scheduler = JobSchedulerStub(remaining_jobs)
    scheduler.run_all()

if __name__ == "__main__":
    main()
