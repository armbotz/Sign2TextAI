# Tests for Module: File Source Block


def test_scan_files():
    """
    Point to a temp directory with 3 dummy files.
    Expect: Yield 3 items with correct paths.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_empty_directory():
    """
    Point to an empty directory.
    Expect: Yield nothing (empty iterator).
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_glob_filtering():
    """
    Dir has 'a.txt' and 'b.jpg'. Pattern is '*.txt'.
    Expect: Yield only 'a.txt'.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_determinism_check():
    """
    Create files 'b.txt', 'a.txt'. Scan.
    Expect: Yield 'a.txt' then 'b.txt' (Sorted).
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_read_v3_schema():
    """
    Mock a V3 Arrow table (flattened cols).
    Expect: Yields V4 dict `{'keypoints': ..., 'text': ...}`.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_read_all():
    """
    Read arrow file without split filter.
    Expect: Yield all rows.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_filter_split():
    """
    Arrow has 'split' col with 'train', 'val'. Config split='train'.
    Expect: Yield only rows where split=='train'.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_memory_mapping():
    """
    Open large file.
    Expect: RAM usage does not spike (uses mmap).
    """
    # TODO: Write test
    assert False, "Test not implemented"
