
import pytest
import os
import shutil
import tempfile
from src.core.io import ensure_dir

def test_create_nested_dir():
    """
    Pass a deep path 'a/b/c'.
    Expect: Directory is created.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        target_dir = os.path.join(tmpdir, "a", "b", "c")
        ensure_dir(target_dir)
        assert os.path.isdir(target_dir)
