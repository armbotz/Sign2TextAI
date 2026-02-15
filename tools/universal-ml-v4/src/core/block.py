# Module: Abstract Block Interface
# The base class for all Data Pipeline Cells. Defines the contract for initialization, processing, and state management.


def __init__(config: Dict):
    """
    Store the configuration. Validate it against the Block's specific Pydantic model if needed.
    Returns: None
    """
    # TODO: Implement __init__
    pass


def process(data: Any):
    """
    Abstract method. Transform input data and return output.
    Returns: Any
    """
    # TODO: Implement process
    pass


def get_state():
    """
    Return any learnable state (e.g., vocab, mean/std). Default returns empty dict.
    Returns: Dict
    """
    # TODO: Implement get_state
    pass


def load_state(state: Dict):
    """
    Load learnable state.
    Returns: None
    """
    # TODO: Implement load_state
    pass
