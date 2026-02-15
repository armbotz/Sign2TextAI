# Module: Runtime Loader Block
# Wraps a Source Block and an Adapter into a PyTorch DataLoader. Handles collation, batching, and multi-processing.


def __init__(source_block: Block, adapter: Adapter, config: Dict):
    """
    Config: `batch_size`, `num_workers`. Constructs a Dataset from source+adapter.
    Returns: None
    """
    # TODO: Implement __init__
    pass


def process():
    """
    Yields batched tensors (on CPU).
    Returns: Iterator[Batch]
    """
    # TODO: Implement process
    pass


def collate_fn(items: List[Dict]):
    """
    Pad sequences to max length in batch. Stack tensors.
    Returns: Dict
    """
    # TODO: Implement collate_fn
    pass
