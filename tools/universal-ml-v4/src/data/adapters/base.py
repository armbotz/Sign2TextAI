# Module: Abstract Data Adapter
# Base class for Runtime Adapters. Defines how a raw Arrow Row is converted to a Tensor Dict.


def __init__(config: Dict):
    """
    Store config.
    Returns: None
    """
    # TODO: Implement __init__
    pass


def get_item(row: Dict):
    """
    Abstract. Transform row data to tensors.
    Returns: Dict[str, Tensor]
    """
    # TODO: Implement get_item
    pass
