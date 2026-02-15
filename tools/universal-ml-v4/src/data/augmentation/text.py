# Module: Text Augmentation
# Applies augmentation to token sequences (Word Dropout, Token Masking). Preserves special tokens.


def __init__(config: Dict):
    """
    Config: `word_dropout_prob`, `special_token_ids` (list of ints to preserve).
    Returns: None
    """
    # TODO: Implement __init__
    pass


def forward(token_ids: List[int]):
    """
    Randomly replace tokens with <UNK> or remove them. NEVER touch tokens in `special_token_ids`.
    Returns: List[int]
    """
    # TODO: Implement forward
    pass
