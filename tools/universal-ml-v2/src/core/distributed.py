def is_main_process() -> bool:
    """
    Returns True if this is the main process (rank 0).
    Dummy implementation for single-process baseline.
    """
    return True

def world_size() -> int:
    """
    Returns the number of processes.
    Dummy implementation: Always 1.
    """
    return 1

def reduce_dict(d: dict) -> dict:
    """
    Reduces a dictionary of tensors across processes.
    Dummy implementation: Returns input as-is.
    """
    return d
