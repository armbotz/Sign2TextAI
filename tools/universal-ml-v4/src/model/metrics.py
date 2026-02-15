# Module: Metric Registry
# Standard interface for evaluation metrics. Ensures all metrics accept the same (preds, targets) format.


def __init__():
    """
    Initialize internal counters (TP, FP, etc.).
    Returns: None
    """
    # TODO: Implement __init__
    pass


def update(preds: Tensor, targets: Tensor):
    """
    Update internal state with batch results.
    Returns: None
    """
    # TODO: Implement update
    pass


def compute():
    """
    Calculate final score and reset state.
    Returns: float
    """
    # TODO: Implement compute
    pass
