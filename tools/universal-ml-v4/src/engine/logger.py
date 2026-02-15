# Module: Unified Logger
# Aggregates multiple logging backends (Console, TensorBoard, WandB) into a single interface. Resilient to backend failures.


def __init__(log_dir: str, config: Dict):
    """
    Initialize active backends based on config.
    Returns: None
    """
    # TODO: Implement __init__
    pass


def log_metrics(metrics: Dict, step: int):
    """
    Dispatch metrics to all active backends. Catch and log exceptions from individual backends without crashing.
    Returns: None
    """
    # TODO: Implement log_metrics
    pass


def log_hyperparams(params: Dict):
    """
    Log configuration parameters.
    Returns: None
    """
    # TODO: Implement log_hyperparams
    pass
