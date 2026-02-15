# Module: Checkpoint Manager
# Handles saving and loading of model artifacts. Supports 'Best' metric tracking, Auto-Resume, and Disk Cleanup.


def __init__(run_dir: str, config: Dict):
    """
    Initialize paths. Config defines metrics to track and `save_top_k`.
    Returns: None
    """
    # TODO: Implement __init__
    pass


def save(runner: Runner, metrics: Dict, step: int):
    """
    Save `last.ckpt`. Check if metrics improved; if so, save `best_{metric}.ckpt`. Prune old checkpoints if exceeding top_k.
    Returns: None
    """
    # TODO: Implement save
    pass


def load(runner: Runner, ckpt_path: str):
    """
    Load state dicts into the runner. Return the 'meta' dict (epoch, step, best_scores).
    Returns: Dict
    """
    # TODO: Implement load
    pass


def _cleanup_old_checkpoints(metric_name: str):
    """
    Keep only the top K checkpoints for a given metric. Delete others.
    Returns: None
    """
    # TODO: Implement _cleanup_old_checkpoints
    pass
