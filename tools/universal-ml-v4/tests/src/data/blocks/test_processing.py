# Tests for Module: ASL Metadata Block


def test_parse_csv():
    """
    Load a dummy CSV with 2 rows.
    Expect: Yield 2 dictionaries with correct fields.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_missing_video_check():
    """
    If config `check_exists=True`, verify it skips missing files.
    Expect: Yield only existing files.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_process_dummy_video():
    """
    Run on a 1-second black video.
    Expect: Return Tensor of shape (Frames, 86, 4).
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_handle_corrupt_video():
    """
    Run on a non-video file.
    Expect: Raise VideoError or return None (depending on config).
    """
    # TODO: Write test
    assert False, "Test not implemented"
