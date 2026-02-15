# Module: File Source Block
# A concrete Data Cell that iterates over files matching a pattern. Ensures deterministic order.


def __init__(config: Dict):
    """
    Config must contain `path` and `glob_pattern`. Initialize the file iterator.
    Returns: None
    """
    # TODO: Implement __init__
    pass


def process(data: Any = None):
    """
    Yields a dictionary `{'path': str, 'metadata': dict}` for each file found.
    Returns: Iterator[Dict]
    """
    # TODO: Implement process
    pass


def _scan_directory(path: str, pattern: str):
    """
    Helper to perform the glob scan. MUST sort the results to ensure determinism.
    Returns: List[str]
    """
    # TODO: Implement _scan_directory
    pass


def __init__(config: Dict):
    """
    Config: `arrow_path`. Open the Arrow file (memory mapped).
    Returns: None
    """
    # TODO: Implement __init__
    pass


def process(indices: List[int] = None):
    """
    If indices provided, yield those rows. Else yield all. Convert V3 flat schema to V4 nested dict on the fly.
    Returns: Iterator[Dict]
    """
    # TODO: Implement process
    pass


def __len__():
    """
    Return total rows in Arrow file.
    Returns: int
    """
    # TODO: Implement __len__
    pass


def __init__(config: Dict):
    """
    Config: `arrow_path`, `split` (optional, e.g., 'train'). Open Arrow table.
    Returns: None
    """
    # TODO: Implement __init__
    pass


def process(indices: List[int] = None):
    """
    Yields rows from the Arrow table. If `split` was configured, only yields rows where column['split'] matches.
    Returns: Iterator[Dict]
    """
    # TODO: Implement process
    pass


def __len__():
    """
    Return count of rows (matching split).
    Returns: int
    """
    # TODO: Implement __len__
    pass


def _filter_indices():
    """
    Pre-compute indices that match the requested split.
    Returns: List[int]
    """
    # TODO: Implement _filter_indices
    pass
