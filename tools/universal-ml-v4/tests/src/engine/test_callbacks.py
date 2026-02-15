# Tests for Module: Checkpoint Manager


def test_save_best_metric():
    """
    Save with val_loss=0.5 (best). Then save with val_loss=0.6 (worse).
    Expect: best_val_loss.ckpt corresponds to the 0.5 state.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_auto_resume():
    """
    Save state. Create new manager. Load state.
    Expect: Restored epoch and best_scores match.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_save_top_k_cleanup():
    """
    Config save_top_k=1. Save 3 times with improving metrics.
    Expect: Only the single best file remains on disk.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_corrupt_checkpoint_recovery():
    """
    Corrupt last.ckpt (write garbage). Attempt load.
    Expect: Raise CheckpointError (Runner should catch and restart or fail gracefully).
    """
    # TODO: Write test
    assert False, "Test not implemented"
