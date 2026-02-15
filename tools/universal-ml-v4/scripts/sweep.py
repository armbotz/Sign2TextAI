# Module: Sweep Script (CLI)
# The entry point for multi-job sweeps. Parses a list of job configs and orchestrates them. Supports resuming.


def main():
    """
    1. Parse CLI args.
    2. Load Sweep Manifest.
    3. Instantiate JobScheduler.
    4. Call scheduler.run_all().
    Returns: None
    """
    # TODO: Implement main
    pass


def _handle_interrupt(signum, frame):
    """
    Catch Ctrl+C. Pass signal to Scheduler to finish current job then stop.
    Returns: None
    """
    # TODO: Implement _handle_interrupt
    pass


def _load_sweep_manifest(path: str):
    """
    Load YAML. Validate it is a list of job configs.
    Returns: List[Dict]
    """
    # TODO: Implement _load_sweep_manifest
    pass


def _filter_completed_jobs(jobs: List[Dict]):
    """
    Check if job output directory exists and contains 'finished' marker. Remove from list if so.
    Returns: List[Dict]
    """
    # TODO: Implement _filter_completed_jobs
    pass
