# Module: Dataset Scan Job
# A standalone process that iterates over the dataset to compute global statistics (Mean/Std) and train the Tokenizer.


def __init__(config: Dict):
    """
    Config: `source_path`, `output_dir`.
    Returns: None
    """
    # TODO: Implement __init__
    pass


def run():
    """
    1. Initialize SourceBlock.
    2. Initialize WelfordScaler and Tokenizer.
    3. Iterate ALL items in source.
    4. Update Scaler/Tokenizer state.
    5. Save `stats.json` and `vocab.json` to output_dir.
    Returns: None
    """
    # TODO: Implement run
    pass
